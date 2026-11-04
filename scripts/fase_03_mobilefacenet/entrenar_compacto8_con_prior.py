"""Destilación regularizada conservando una proyección de la cabeza preentrenada."""

import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import numpy_helper

from scripts.fase_03_mobilefacenet.entrenar_compacto8 import (
    normalizar, tensor, tronco, exportar, generar_pares, puntuar, medir,
)
from scripts.fase_03_mobilefacenet.comparar_variantes_mobilefacenet import escribir_csv, resumen_metricas
from scripts.fase_03_mobilefacenet.evaluar_mobilefacenet import calibrar


def proyeccion_previa(modelo, lado, base):
    pesos = {p.name:numpy_helper.to_array(p).astype(np.float64) for p in onnx.load(modelo).graph.initializer}
    celda = (lado+15)//16
    transformacion = []
    for indice in range(celda*celda):
        impulso = np.zeros((celda,celda),dtype=np.float64)
        impulso.flat[indice] = 1
        transformacion.append(cv2.resize(impulso,(7,7)).reshape(-1))
    transformacion = np.array(transformacion).T
    fc = pesos["fc.weight"].reshape(512,64,49)
    fc = (fc@transformacion).reshape(512,-1)
    original = onnx.load(modelo)
    bn = next(n for n in original.graph.node if n.op_type=="BatchNormalization")
    epsilon = next((a.f for a in bn.attribute if a.name=="epsilon"),1e-5)
    escala = pesos["features.weight"]/np.sqrt(pesos["features.running_var"]+epsilon)
    fc = fc*escala[:,None]
    sesgo = (pesos["fc.bias"]-pesos["features.running_mean"])*escala+pesos["features.bias"]
    return fc.T@base, sesgo@base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--modelo",type=Path,required=True)
    p.add_argument("--salida",type=Path,required=True)
    p.add_argument("--solo-profesor",action="store_true",help="Guarda las referencias del profesor y termina.")
    args=p.parse_args()
    cv2.setNumThreads(1)
    args.salida.mkdir(parents=True,exist_ok=False)
    datos=np.load(args.cache/"entradas.npz")
    completas,mascaras=datos["completo"],datos["regiones8"]
    nombres,particiones=datos["nombres"],datos["particiones"]
    train=np.where(particiones=="entrenamiento")[0]
    val=np.where(particiones=="validacion")[0]
    test=np.where(particiones=="prueba")[0]
    rng=np.random.default_rng(20261103)
    val_pares=generar_pares(val,nombres,rng)
    test_pares=generar_pares(test,nombres,rng)
    for nombre,pares in (("validacion",val_pares),("prueba",test_pares)):
        escribir_csv(args.salida/f"pares_{nombre}.csv",[{"a":nombres[a],"b":nombres[b],"real":y} for a,b,y in pares])
    for nombre in ("particion_predefinida.csv","preparacion.csv"):
        (args.salida/nombre).write_bytes((args.cache/nombre).read_bytes())
    config=json.loads((args.cache/"protocolo_predefinido.json").read_text())
    config["entrenamiento"]="Backbone congelado; destilacion de cabeza con prior de pesos preentrenados"
    config["regularizaciones"]=[0.1,1.0,10.0,100.0]
    (args.salida/"protocolo_predefinido.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    teacher=cv2.dnn.readNetFromONNX(str(args.modelo))
    raw=[]
    for i,imagen in enumerate(completas):
        teacher.setInput(tensor(imagen,112))
        raw.append(teacher.forward().reshape(-1).astype(np.float64))
        if (i+1)%1500==0:
            print(f"Profesor {i+1}/{len(completas)}",flush=True)
    raw=np.array(raw)
    np.save(args.salida/"teacher_raw.npy",raw)
    if args.solo_profesor:
        print(f"Referencias del profesor guardadas en {args.salida}",flush=True)
        return
    profesor=normalizar(raw)
    _,vectores=np.linalg.eigh(profesor[train].T@profesor[train])
    base=vectores[:,-128:]
    targets=raw[train]@base
    np.save(args.salida/"base_proyeccion.npy",base)
    umbral_teacher=calibrar(*puntuar(profesor,val_pares))
    metrica_teacher_val=resumen_metricas(*puntuar(profesor,val_pares),umbral_teacher)
    muestra=val[:min(100,len(val))]
    latencia_base=medir(teacher,[completas[i] for i in muestra],112)
    with (args.salida/"preparacion.csv").open(encoding="utf-8-sig") as f:
        preparacion=list(csv.DictReader(f))
    nombres_val=set(nombres[val])
    datos_val=[f for f in preparacion if f["foto"] in nombres_val]
    media_prep=float(np.median([float(f["preparacion_ms"]) for f in datos_val]))
    media_mascara=float(np.median([float(f["regiones8_ms"]) for f in datos_val]))
    total_base=media_prep+latencia_base["mediana_ms"]
    candidatos=[]
    for lado in config["lados"]:
        modelo_tronco=tronco(args.modelo,lado)
        ruta_tronco=args.salida/f"tronco_{lado}.onnx"
        onnx.save(modelo_tronco,ruta_tronco)
        red=cv2.dnn.readNetFromONNX(str(ruta_tronco))
        rasgos=[]
        for i,imagen in enumerate(mascaras):
            red.setInput(tensor(imagen,lado))
            rasgos.append(red.forward().reshape(-1))
            if (i+1)%2000==0:
                print(f"Rasgos {lado}: {i+1}/{len(mascaras)}",flush=True)
        rasgos=np.array(rasgos,dtype=np.float64)
        np.save(args.salida/f"rasgos_{lado}.npy",rasgos.astype(np.float32))
        previo,bias_previo=proyeccion_previa(args.modelo,lado,base)
        escala=np.maximum(rasgos[train].std(axis=0),1e-4)
        x=np.column_stack((rasgos[train]/escala,np.ones(len(train))))
        residuos=targets-(rasgos[train]@previo+bias_previo)
        cov=x.T@x
        correlacion=x.T@residuos
        for reg in config["regularizaciones"]:
            inicio=time.perf_counter()
            delta=np.linalg.solve(cov+np.eye(cov.shape[0])*reg*np.trace(cov)/cov.shape[0],correlacion)
            pesos=previo+delta[:-1]/escala[:,None]
            sesgo=bias_previo+delta[-1]
            pred_raw=rasgos@pesos+sesgo
            embeddings=normalizar(pred_raw)
            scores,etiquetas=puntuar(embeddings,val_pares)
            umbral=calibrar(scores,etiquetas)
            metricas=resumen_metricas(scores,etiquetas,umbral)
            ruta=args.salida/f"compacto8_prior_{lado}_r{reg}.onnx"
            exportar(modelo_tronco,pesos,sesgo,ruta)
            comprobacion=cv2.dnn.readNetFromONNX(str(ruta))
            comprobacion.setInput(tensor(mascaras[int(val[0])],lado))
            if not np.allclose(normalizar(comprobacion.forward().reshape(-1)),embeddings[val[0]],atol=2e-4):
                raise ValueError("La exportacion no coincide con el modelo entrenado.")
            tiempo_val=medir(comprobacion,[mascaras[i] for i in muestra],lado)
            reduccion=1-(media_prep+media_mascara+tiempo_val["mediana_ms"])/total_base
            candidato={
                "lado":lado,"regularizacion":reg,"archivo":ruta.name,"bytes":ruta.stat().st_size,
                "umbral":umbral,"reduccion_pipeline_val":reduccion,
                "cumple_val":bool(reduccion>=0.25 and metrica_teacher_val["exactitud"]-metricas["exactitud"]<=0.01),
                "mse_entrenamiento":float(np.mean((pred_raw[train]-targets)**2)),
                "mse_prior_sin_ajuste":float(np.mean(residuos**2)),
                "segundos_cabeza":time.perf_counter()-inicio,**metricas,
            }
            candidatos.append(candidato)
            escribir_csv(args.salida/"validacion_candidatos.csv",candidatos)
            np.save(args.salida/f"embeddings_{lado}_r{reg}.npy",embeddings)
            print(f"Val {lado} r={reg}: acc={metricas['exactitud']:.4f}, ahorro={reduccion:.2%}",flush=True)
    elegibles=[c for c in candidatos if c["cumple_val"]]
    elegido=max(elegibles or candidatos,key=lambda c:(c["exactitud_balanceada"],-c["lado"]))
    (args.salida/"seleccion_congelada.json").write_text(json.dumps(elegido,indent=2),encoding="utf-8")
    embedding=np.load(args.salida/f"embeddings_{elegido['lado']}_r{elegido['regularizacion']}.npy")
    scores,etiquetas=puntuar(embedding,test_pares)
    scores_base,etiquetas_base=puntuar(profesor,test_pares)
    metrica_alumno=resumen_metricas(scores,etiquetas,elegido["umbral"])
    metrica_base=resumen_metricas(scores_base,etiquetas_base,umbral_teacher)
    alumno=cv2.dnn.readNetFromONNX(str(args.salida/elegido["archivo"]))
    muestra_test=test[:min(200,len(test))]
    tiempo_base=medir(teacher,[completas[i] for i in muestra_test],112)
    tiempo_alumno=medir(alumno,[mascaras[i] for i in muestra_test],elegido["lado"])
    nombres_test=set(nombres[test])
    datos_test=[f for f in preparacion if f["foto"] in nombres_test]
    ms_prep=np.array([float(f["preparacion_ms"]) for f in datos_test])
    ms_mascara=np.array([float(f["regiones8_ms"]) for f in datos_test])
    total_base=float(np.median(ms_prep))+tiempo_base["mediana_ms"]
    total_alumno=float(np.median(ms_prep+ms_mascara))+tiempo_alumno["mediana_ms"]
    ahorro=1-total_alumno/total_base
    caida=metrica_base["exactitud"]-metrica_alumno["exactitud"]
    resumen={
        "protocolo":config,"seleccion":elegido,"fotos_train":len(train),"fotos_val":len(val),"fotos_test":len(test),
        "pares_val":len(val_pares),"pares_test":len(test_pares),
        "baseline_completo":{"umbral":umbral_teacher,**metrica_base,**tiempo_base,"pipeline_estimado_ms":total_base},
        "alumno8":{**metrica_alumno,**tiempo_alumno,"pipeline_estimado_ms":total_alumno},
        "reduccion_pipeline":ahorro,"caida_exactitud_pp":100*caida,
        "cumple_objetivo_piloto":bool(ahorro>=0.25 and caida<=0.01),
        "modelo_profesor_sha256":hashlib.sha256(args.modelo.read_bytes()).hexdigest(),
    }
    for nombre,scores_modelo,umbral in (("alumno8",scores,elegido["umbral"]),("baseline_completo",scores_base,umbral_teacher)):
        escribir_csv(args.salida/f"decisiones_{nombre}.csv",[
            {"a":nombres[a],"b":nombres[b],"real":y,"score":float(s),"prediccion":int(s>=umbral),"umbral":umbral}
            for (a,b,y),s in zip(test_pares,scores_modelo)])
    (args.salida/"resultado_entrenamiento.json").write_text(json.dumps(resumen,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in resumen.items() if k!="protocolo"},indent=2),flush=True)


if __name__=="__main__":
    main()
