"""Adapta la cabeza a ocho regiones y calibra INT8 a resolución 112."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from scripts.fase_03_mobilefacenet.entrenar_compacto8 import tronco, exportar, tensor, normalizar, puntuar, medir, generar_pares
from scripts.fase_03_mobilefacenet.entrenar_compacto8_con_prior import proyeccion_previa
from scripts.fase_03_mobilefacenet.comparar_variantes_mobilefacenet import escribir_csv, resumen_metricas
from scripts.fase_03_mobilefacenet.evaluar_mobilefacenet import calibrar


def sesion(ruta):
    opciones=ort.SessionOptions()
    opciones.intra_op_num_threads=1
    opciones.inter_op_num_threads=1
    return ort.InferenceSession(str(ruta),opciones,providers=["CPUExecutionProvider"])


def embeddings(session,imagenes):
    nombre=session.get_inputs()[0].name
    return normalizar(np.array([session.run(None,{nombre:tensor(img,112)})[0].reshape(-1) for img in imagenes]))


def latencia(session,imagenes):
    nombre=session.get_inputs()[0].name
    entrada=tensor(imagenes[0],112)
    for _ in range(10):
        session.run(None,{nombre:entrada})
    tiempos=[]
    for imagen in imagenes:
        inicio=time.perf_counter()
        session.run(None,{nombre:tensor(imagen,112)})
        tiempos.append((time.perf_counter()-inicio)*1000)
    return {"mediana_ms":float(np.median(tiempos)),"p95_ms":float(np.percentile(tiempos,95))}


class Calibracion(CalibrationDataReader):
    def __init__(self, nombre, imagenes):
        self.nombre=nombre
        self.imagenes=iter(imagenes)

    def get_next(self):
        imagen=next(self.imagenes,None)
        return None if imagen is None else {self.nombre:tensor(imagen,112)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for nombre in ("cache","referencia","modelo","salida"):
        parser.add_argument(f"--{nombre}",type=Path,required=True)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    args.salida.mkdir(parents=True,exist_ok=False)
    datos=np.load(args.cache/"entradas.npz")
    completas,mascaras=datos["completo"],datos["regiones8"]
    nombres,particiones=datos["nombres"],datos["particiones"]
    train=np.where(particiones=="entrenamiento")[0]
    val=np.where(particiones=="validacion")[0]
    test=np.where(particiones=="prueba")[0]
    rng=np.random.default_rng(20261103)
    pares_val=generar_pares(val,nombres,rng)
    pares_test=generar_pares(test,nombres,rng)
    raw=np.load(args.referencia/"teacher_raw.npy")
    config={
        "metodo":"Ajuste ridge de cabeza 512 con prior preentrenado + calibracion QDQ INT8",
        "resolucion":112,"regularizaciones":[0.1,1.0,10.0,100.0],
        "calibracion_int8":"256 fotos de entrenamiento, semilla 20261103",
        "nota_evaluacion":"Prueba reutilizada despues del ensayo compacto anterior; resultado exploratorio",
    }
    (args.salida/"protocolo.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    modelo_tronco=tronco(args.modelo,112)
    ruta_tronco=args.salida/"tronco112.onnx"
    onnx.save(modelo_tronco,ruta_tronco)
    red=cv2.dnn.readNetFromONNX(str(ruta_tronco))
    rasgos=[]
    for i,img in enumerate(mascaras):
        red.setInput(tensor(img,112))
        rasgos.append(red.forward().reshape(-1))
        if (i+1)%1500==0:
            print(f"Rasgos 112 {i+1}/{len(mascaras)}",flush=True)
    rasgos=np.array(rasgos,dtype=np.float64)
    previo,bias=proyeccion_previa(args.modelo,112,np.eye(512))
    escala=np.maximum(rasgos[train].std(axis=0),1e-4)
    x=np.column_stack((rasgos[train]/escala,np.ones(len(train))))
    residuos=raw[train]-(rasgos[train]@previo+bias)
    cov=x.T@x
    correlacion=x.T@residuos
    candidatos=[]
    for reg in config["regularizaciones"]:
        delta=np.linalg.solve(cov+np.eye(cov.shape[0])*reg*np.trace(cov)/cov.shape[0],correlacion)
        pesos=previo+delta[:-1]/escala[:,None]
        sesgo=bias+delta[-1]
        pred=rasgos@pesos+sesgo
        vectores=normalizar(pred)
        umbral=calibrar(*puntuar(vectores,pares_val))
        metricas=resumen_metricas(*puntuar(vectores,pares_val),umbral)
        archivo=args.salida/f"adaptado8_112_r{reg}.onnx"
        exportar(modelo_tronco,pesos,sesgo,archivo)
        np.save(args.salida/f"embeddings_r{reg}.npy",vectores)
        candidatos.append({
            "regularizacion":reg,"archivo":archivo.name,"umbral":umbral,
            "mse_entrenamiento":float(np.mean((pred[train]-raw[train])**2)),
            "mse_prior":float(np.mean(residuos**2)),**metricas,
        })
        print(f"Adaptacion 112 reg={reg}: val={metricas['exactitud']:.4f}",flush=True)
    escribir_csv(args.salida/"validacion_adaptacion.csv",candidatos)
    mejor=max(candidatos,key=lambda c:c["exactitud_balanceada"])
    (args.salida/"seleccion_adaptacion.json").write_text(json.dumps(mejor,indent=2),encoding="utf-8")
    fp32=args.salida/mejor["archivo"]
    int8=args.salida/"adaptado8_112_int8.onnx"
    # QDQ por canal necesita el atributo axis disponible desde opset 13.
    modelo13=onnx.version_converter.convert_version(onnx.load(fp32),13)
    ruta13=args.salida/"adaptado8_fp32_opset13.onnx"
    onnx.checker.check_model(modelo13)
    onnx.save(modelo13,ruta13)
    seleccion=rng.choice(train,size=min(256,len(train)),replace=False)
    nombre=sesion(fp32).get_inputs()[0].name
    print("Calibrando INT8...",flush=True)
    quantize_static(
        str(ruta13),str(int8),Calibracion(nombre,mascaras[seleccion]),
        quant_format=QuantFormat.QDQ,per_channel=True,
        activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv","Gemm"],
    )
    resultados={}
    casos={
        "completo_fp32":(args.modelo,completas),
        "ocho_sin_ajuste_fp32":(args.modelo,mascaras),
        "ocho_entrenado_fp32":(fp32,mascaras),
        "ocho_entrenado_int8":(int8,mascaras),
    }
    # Valida y evalúa las configuraciones fijadas, sin volver a ajustar usando prueba.
    for nombre,(modelo,imagenes) in casos.items():
        session=sesion(modelo)
        indices_evaluar=np.concatenate((val,test))
        vectores=np.zeros((len(nombres),512),dtype=np.float64)
        vectores[indices_evaluar]=embeddings(session,imagenes[indices_evaluar])
        umbral=calibrar(*puntuar(vectores,pares_val))
        metricas_val=resumen_metricas(*puntuar(vectores,pares_val),umbral)
        scores,etiquetas=puntuar(vectores,pares_test)
        metricas=resumen_metricas(scores,etiquetas,umbral)
        tiempos=latencia(session,[imagenes[i] for i in test[:200]])
        resultados[nombre]={"modelo":modelo.name,"bytes":modelo.stat().st_size,
                           "umbral":umbral,"exactitud_validacion":metricas_val["exactitud"],
                           **metricas,**tiempos}
        escribir_csv(args.salida/f"decisiones_{nombre}.csv",[
            {"a":nombres[a],"b":nombres[b],"real":y,"score":float(s),"prediccion":int(s>=umbral)}
            for (a,b,y),s in zip(pares_test,scores)])
        print(f"{nombre}: {metricas['exactitud']:.2%}, {tiempos['mediana_ms']:.3f} ms",flush=True)
    with (args.cache/"preparacion.csv").open(encoding="utf-8-sig") as f:
        prep=list(csv.DictReader(f))
    fotos_test=set(nombres[test])
    prep=[r for r in prep if r["foto"] in fotos_test]
    ms_prep=np.array([float(r["preparacion_ms"]) for r in prep])
    ms_mascara=np.array([float(r["regiones8_ms"]) for r in prep])
    for nombre,medidas in resultados.items():
        ms=ms_prep if nombre=="completo_fp32" else ms_prep+ms_mascara
        medidas["pipeline_estimado_ms"]=float(np.median(ms))+medidas["mediana_ms"]
    original=cv2.dnn.readNetFromONNX(str(args.modelo))
    resultados["completo_opencv"]={
        **medir(original,[completas[i] for i in test[:200]],112),
    }
    resultados["completo_opencv"]["pipeline_estimado_ms"]=float(np.median(ms_prep))+resultados["completo_opencv"]["mediana_ms"]
    informe={
        "configuracion":config,"fotos_train":len(train),"pares_val":len(pares_val),"pares_test":len(pares_test),
        "seleccion":mejor,"resultados":resultados,
    }
    (args.salida/"resultado_cuantizacion.json").write_text(json.dumps(informe,indent=2),encoding="utf-8")
    print(json.dumps(resultados,indent=2),flush=True)


if __name__=="__main__":
    main()
