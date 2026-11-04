"""Entrena por destilación una cabeza compacta sobre un backbone congelado."""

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
from onnx import TensorProto, helper, numpy_helper

from scripts.fase_03_mobilefacenet.comparar_variantes_mobilefacenet import (
    preparar, resumen_metricas, escribir_csv,
)
from scripts.fase_03_mobilefacenet.evaluar_mobilefacenet import calibrar
from scripts.fase_03_mobilefacenet.preparar_lfw import leer
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def normalizar(filas):
    return filas / np.maximum(np.linalg.norm(filas, axis=-1, keepdims=True), 1e-12)


def tensor(imagen, lado):
    return cv2.dnn.blobFromImage(
        cv2.resize(imagen, (lado, lado)), 1/127.5, (lado,lado),
        (127.5,)*3, swapRB=True,
    )


def tronco(modelo, lado):
    """Conserva las capas anteriores al Flatten del checkpoint auditado."""
    original = onnx.load(modelo)
    nodo_flatten = next(n for n in original.graph.node if n.op_type == "Flatten")
    fin = nodo_flatten.input[0]
    nodos = []
    for nodo in original.graph.node:
        if nodo.op_type == "Flatten":
            break
        nodos.append(copy.deepcopy(nodo))
    utilizados = {nombre for n in nodos for nombre in n.input}
    pesos = [copy.deepcopy(p) for p in original.graph.initializer if p.name in utilizados]
    entrada = helper.make_tensor_value_info(original.graph.input[0].name, TensorProto.FLOAT, [1,3,lado,lado])
    nodos.append(helper.make_node("Flatten", [fin], ["rasgos"], axis=1))
    # El tensor anterior a Flatten tiene 64 canales en este checkpoint.
    # Se verifica su dimensión por inferencia de formas en cada candidato.
    salida = helper.make_tensor_value_info("rasgos", TensorProto.FLOAT, [1,64*((lado+15)//16)**2])
    grafo = helper.make_graph(nodos, f"tronco_{lado}", [entrada], [salida], pesos)
    compacto = helper.make_model(grafo, opset_imports=list(original.opset_import), ir_version=original.ir_version)
    onnx.checker.check_model(compacto)
    return compacto


def exportar(trunk, pesos, sesgo, ruta):
    modelo = copy.deepcopy(trunk)
    modelo.graph.node.append(helper.make_node("Gemm", ["rasgos", "proyeccion", "sesgo"], ["embedding"]))
    modelo.graph.initializer.extend([
        numpy_helper.from_array(pesos.astype(np.float32), "proyeccion"),
        numpy_helper.from_array(sesgo.astype(np.float32), "sesgo"),
    ])
    del modelo.graph.output[:]
    modelo.graph.output.append(helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1,pesos.shape[1]]))
    onnx.checker.check_model(modelo)
    onnx.save(modelo, ruta)


def generar_pares(indices, nombres, rng):
    grupos = {}
    for i in indices:
        grupos.setdefault(Path(nombres[i]).parent.name, []).append(i)
    positivos = []
    for imagenes in grupos.values():
        candidatos = [(a,b,1) for pos,a in enumerate(imagenes) for b in imagenes[pos+1:]]
        rng.shuffle(candidatos)
        positivos.extend(candidatos[:10])
    identidades = sorted(k for k,v in grupos.items() if len(v) >= 2)
    if len(identidades) < 2 or not positivos:
        raise ValueError("Se requieren al menos dos identidades con dos fotos alineadas.")
    negativos = set()
    while len(negativos) < len(positivos):
        a,b = rng.choice(identidades, 2, replace=False)
        ia,ib = int(rng.choice(grupos[a])),int(rng.choice(grupos[b]))
        negativos.add((min(ia,ib), max(ia,ib), 0))
    return positivos + sorted(negativos)


def puntuar(embeddings, pares):
    return (
        np.array([np.dot(embeddings[a], embeddings[b]) for a,b,_ in pares]),
        np.array([y for _,_,y in pares]),
    )


def medir(red, imagenes, lado):
    red.setInput(tensor(imagenes[0], lado))
    for _ in range(10):
        red.forward()
    tiempos = []
    for imagen in imagenes:
        inicio = time.perf_counter()
        red.setInput(tensor(imagen, lado))
        red.forward()
        tiempos.append((time.perf_counter()-inicio)*1000)
    return {"mediana_ms":float(np.median(tiempos)), "p95_ms":float(np.percentile(tiempos,95))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for nombre in ("datos","modelo","blazeface","facemesh","salida"):
        p.add_argument(f"--{nombre}", type=Path, required=True)
    p.add_argument("--max-entrenamiento", type=int, default=4500)
    p.add_argument("--solo-preparar", action="store_true", help="Guarda las entradas y termina antes del entrenamiento.")
    args = p.parse_args()
    cv2.setNumThreads(1)
    rng = np.random.default_rng(20261103)
    args.salida.mkdir(parents=True, exist_ok=False)
    vistos = {Path(f).parent.name for archivo in ("pairsDevTrain.txt","pairsDevTest.txt")
              for a,b,_ in leer(args.datos/archivo) for f in (a,b)}
    grupos = {d.name:sorted(d.glob("*.jpg")) for d in (args.datos/"lfw").iterdir() if d.is_dir()}
    nuevos = sorted(k for k,v in grupos.items() if k not in vistos and len(v)>=2)
    rng.shuffle(nuevos)
    ident_val = set(nuevos[:len(nuevos)//2])
    ident_test = set(nuevos[len(nuevos)//2:])
    fotos_train = sorted(f for k,v in grupos.items() if k not in ident_val|ident_test for f in v)
    rng.shuffle(fotos_train)
    fotos_train = fotos_train[:args.max_entrenamiento]
    seleccion = [(f,"entrenamiento") for f in fotos_train]
    seleccion += [(f,"validacion") for k in sorted(ident_val) for f in grupos[k]]
    seleccion += [(f,"prueba") for k in sorted(ident_test) for f in grupos[k]]
    escribir_csv(args.salida/"particion_predefinida.csv", [
        {"foto":f.relative_to(args.datos/"lfw").as_posix(), "identidad":f.parent.name, "particion":s}
        for f,s in seleccion
    ])
    config = {
        "semilla":20261103, "entrenamiento":"Backbone congelado; cabeza lineal ridge por destilacion",
        "lados":[64,80,96], "regularizaciones":[0.001,0.01,0.1],
        "embedding":128, "val_identidades":sorted(ident_val), "test_identidades":sorted(ident_test),
        "criterio":"Primero candidatos con caida de exactitud <=1pp y reduccion de pipeline >=25% en validacion; mayor exactitud balanceada entre ellos; si ninguno cumple, mayor exactitud balanceada y reportar incumplimiento",
        "objetivo_latencia_pipeline_reduccion":0.25, "tolerancia_exactitud_pp":1.0,
    }
    (args.salida/"protocolo_predefinido.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    opciones_b = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(args.blazeface)),
        min_detection_confidence=0.50, min_suppression_threshold=0.30)
    opciones_m = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(args.facemesh)),
        num_faces=1, min_face_detection_confidence=0.30, min_face_presence_confidence=0.30)
    nombres, particiones, completas, mascaras, registros = [],[],[],[],[]
    with vision.FaceDetector.create_from_options(opciones_b) as detector, vision.FaceLandmarker.create_from_options(opciones_m) as malla:
        for i,(foto,particion) in enumerate(seleccion):
            imagen = cv2.imread(str(foto))
            fila, datos = preparar(imagen,detector,malla)
            fila.update({"foto":foto.relative_to(args.datos/"lfw").as_posix(),"particion":particion})
            registros.append(fila)
            if datos is not None and fila["regiones8_cantidad"]==8:
                entradas,_ = datos
                nombres.append(fila["foto"])
                particiones.append(particion)
                completas.append(entradas["completo"])
                mascaras.append(entradas["regiones8"])
            if (i+1)%500==0:
                print(f"Preparacion {i+1}/{len(seleccion)}",flush=True)
    campos = sorted({k for fila in registros for k in fila})
    escribir_csv(args.salida/"preparacion.csv",[{k:f.get(k,"") for k in campos} for f in registros])
    np.savez(args.salida/"entradas.npz", completo=np.array(completas), regiones8=np.array(mascaras),
             nombres=np.array(nombres), particiones=np.array(particiones))
    if args.solo_preparar:
        print(f"Entradas preparadas en {args.salida}", flush=True)
        return
    nombres = np.array(nombres)
    particiones = np.array(particiones)
    train = np.where(particiones=="entrenamiento")[0]
    val = np.where(particiones=="validacion")[0]
    test = np.where(particiones=="prueba")[0]
    val_pares = generar_pares(val,nombres,rng)
    test_pares = generar_pares(test,nombres,rng)
    for nombre,pares in (("validacion",val_pares),("prueba",test_pares)):
        escribir_csv(args.salida/f"pares_{nombre}.csv",[
            {"a":nombres[a],"b":nombres[b],"real":y} for a,b,y in pares])
    teacher = cv2.dnn.readNetFromONNX(str(args.modelo))
    profesor = []
    for i,imagen in enumerate(completas):
        teacher.setInput(tensor(imagen,112))
        profesor.append(normalizar(teacher.forward().reshape(-1)))
        if (i+1)%1000==0:
            print(f"Profesor {i+1}/{len(completas)}",flush=True)
    profesor = np.array(profesor,dtype=np.float64)
    valores,vectores = np.linalg.eigh(profesor[train].T@profesor[train])
    base = vectores[:,-128:]
    targets = profesor[train]@base
    media_target = targets.mean(axis=0)
    objetivos = targets-media_target
    umbral_teacher = calibrar(*puntuar(profesor,val_pares))
    metricas_teacher_val = resumen_metricas(*puntuar(profesor,val_pares),umbral_teacher)
    muestra_val = val[:min(100,len(val))]
    tiempo_base_val = medir(teacher,[completas[i] for i in muestra_val],112)
    datos_val = [f for f in registros if f["particion"]=="validacion" and f["foto"] in set(nombres[val])]
    preparacion_val = float(np.median([f["preparacion_ms"] for f in datos_val]))
    mascara_val = float(np.median([f["regiones8_ms"] for f in datos_val]))
    pipeline_base_val = preparacion_val+tiempo_base_val["mediana_ms"]
    candidatos = []
    for lado in config["lados"]:
        modelo_tronco = tronco(args.modelo,lado)
        ruta_tronco = args.salida/f"tronco_{lado}.onnx"
        onnx.save(modelo_tronco,ruta_tronco)
        red = cv2.dnn.readNetFromONNX(str(ruta_tronco))
        rasgos=[]
        for i,imagen in enumerate(mascaras):
            red.setInput(tensor(imagen,lado))
            rasgos.append(red.forward().reshape(-1))
            if (i+1)%1500==0:
                print(f"Alumno {lado} {i+1}/{len(mascaras)}",flush=True)
        rasgos = np.array(rasgos,dtype=np.float64)
        media = rasgos[train].mean(axis=0)
        escala = np.maximum(rasgos[train].std(axis=0),1e-4)
        x = (rasgos[train]-media)/escala
        cov = x.T@x
        correlacion = x.T@objetivos
        for reg in config["regularizaciones"]:
            inicio = time.perf_counter()
            sistema = cov + np.eye(cov.shape[0])*reg*np.trace(cov)/cov.shape[0]
            pesos = np.linalg.solve(sistema,correlacion)/escala[:,None]
            sesgo = media_target-media@pesos
            salida = normalizar(rasgos@pesos+sesgo)
            scores,etiquetas = puntuar(salida,val_pares)
            umbral = calibrar(scores,etiquetas)
            medidas = resumen_metricas(scores,etiquetas,umbral)
            ruta = args.salida/f"compacto8_{lado}_r{reg}.onnx"
            exportar(modelo_tronco,pesos,sesgo,ruta)
            # Comprueba que el modelo exportado reproduce la cabeza entrenada.
            prueba_red = cv2.dnn.readNetFromONNX(str(ruta))
            prueba_red.setInput(tensor(mascaras[int(val[0])],lado))
            obtenido = normalizar(prueba_red.forward().reshape(-1))
            if not np.allclose(obtenido,salida[val[0]],atol=2e-4):
                raise ValueError("La exportacion ONNX no reproduce la proyeccion entrenada.")
            latencia_val = medir(prueba_red,[mascaras[i] for i in muestra_val],lado)
            reduccion_val = 1-(preparacion_val+mascara_val+latencia_val["mediana_ms"])/pipeline_base_val
            np.save(args.salida/f"embeddings_{lado}_r{reg}.npy",salida)
            candidato = {"lado":lado,"regularizacion":reg,"umbral":umbral,
                         "archivo":ruta.name,"bytes":ruta.stat().st_size,
                         "segundos_entrenamiento_cabeza":time.perf_counter()-inicio,
                         "reduccion_pipeline_val":reduccion_val,
                         "cumple_val":bool(reduccion_val>=0.25 and metricas_teacher_val["exactitud"]-medidas["exactitud"]<=0.01),
                         **medidas}
            candidatos.append(candidato)
            print(f"Validacion {lado} reg {reg}: {medidas['exactitud']:.4f}",flush=True)
    escribir_csv(args.salida/"validacion_candidatos.csv",candidatos)
    elegibles = [c for c in candidatos if c["cumple_val"]]
    elegido = max(elegibles or candidatos,key=lambda c:(c["exactitud_balanceada"],-c["lado"]))
    (args.salida/"seleccion_congelada.json").write_text(json.dumps(elegido,indent=2),encoding="utf-8")
    # Las decisiones de prueba se calculan únicamente para el candidato seleccionado.
    embeddings = np.load(args.salida/f"embeddings_{elegido['lado']}_r{elegido['regularizacion']}.npy")
    scores,etiquetas = puntuar(embeddings,test_pares)
    alumno_metricas = resumen_metricas(scores,etiquetas,elegido["umbral"])
    scores_teacher,etiquetas_teacher = puntuar(profesor,test_pares)
    teacher_metricas = resumen_metricas(scores_teacher,etiquetas_teacher,umbral_teacher)
    alumno = cv2.dnn.readNetFromONNX(str(args.salida/elegido["archivo"]))
    medicion = test[:min(200,len(test))]
    tiempo_teacher = medir(teacher,[completas[i] for i in medicion],112)
    tiempo_alumno = medir(alumno,[mascaras[i] for i in medicion],elegido["lado"])
    filas_tiempo = [f for f in registros if f["particion"]=="prueba" and f["foto"] in set(nombres[test])]
    preparacion = np.array([f["preparacion_ms"] for f in filas_tiempo])
    construccion = np.array([f["regiones8_ms"] for f in filas_tiempo])
    total_teacher = float(np.median(preparacion))+tiempo_teacher["mediana_ms"]
    total_alumno = float(np.median(preparacion+construccion))+tiempo_alumno["mediana_ms"]
    reduccion = 1-total_alumno/total_teacher
    caida = teacher_metricas["exactitud"]-alumno_metricas["exactitud"]
    resumen = {
        "protocolo":config,"seleccion":elegido,"fotos_train":len(train),"fotos_val":len(val),"fotos_test":len(test),
        "pares_val":len(val_pares),"pares_test":len(test_pares),
        "baseline_completo":{"umbral":umbral_teacher,**teacher_metricas,**tiempo_teacher,"pipeline_estimado_ms":total_teacher},
        "alumno8":{**alumno_metricas,**tiempo_alumno,"pipeline_estimado_ms":total_alumno},
        "reduccion_pipeline":reduccion,"caida_exactitud_pp":100*caida,
        "cumple_objetivo_piloto":bool(reduccion>=0.25 and caida<=0.01),
        "modelo_profesor_sha256":hashlib.sha256(args.modelo.read_bytes()).hexdigest(),
    }
    for nombre,scores_modelo,umbral in (("alumno8",scores,elegido["umbral"]),("baseline_completo",scores_teacher,umbral_teacher)):
        escribir_csv(args.salida/f"decisiones_{nombre}.csv",[
            {"a":nombres[a],"b":nombres[b],"real":y,"score":float(s),"prediccion":int(s>=umbral),"umbral":umbral}
            for (a,b,y),s in zip(test_pares,scores_modelo)])
    (args.salida/"resultado_entrenamiento.json").write_text(json.dumps(resumen,indent=2),encoding="utf-8")
    print(json.dumps(resumen,indent=2),flush=True)


if __name__=="__main__":
    main()
