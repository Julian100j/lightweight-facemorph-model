"""Compara MobileFaceNet con rostro completo y máscaras de 4 y 8 regiones."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from scripts.fase_02_facemesh.regiones_facemesh import REGIONES_BASE, extraer_regiones
from scripts.fase_03_mobilefacenet.evaluar_mobilefacenet import calibrar, metricas
from scripts.fase_03_mobilefacenet.preparar_lfw import PLANTILLA, leer

VARIANTES = ("completo", "regiones4", "regiones8")


def escribir_csv(ruta, filas):
    with ruta.open("w", encoding="utf-8-sig", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def sha256(ruta):
    with ruta.open("rb") as archivo:
        return hashlib.file_digest(archivo, "sha256").hexdigest()


def seleccionar(detecciones, ancho, alto):
    """LFW sitúa el sujeto etiquetado en el centro de la imagen."""
    def distancia(deteccion):
        caja = deteccion.bounding_box
        cx = (caja.origin_x + caja.width / 2) / ancho
        cy = (caja.origin_y + caja.height / 2) / alto
        return (cx - 0.5) ** 2 + (cy - 0.5) ** 2
    return min(detecciones, key=distancia)


def preparar(imagen, detector, malla):
    alto, ancho = imagen.shape[:2]
    inicio = time.perf_counter()
    rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    resultado = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    fila = {"estado": "sin_blazeface", "candidatos": len(resultado.detections)}
    if not resultado.detections:
        fila["preparacion_ms"] = (time.perf_counter() - inicio) * 1000
        return fila, None
    caja = seleccionar(resultado.detections, ancho, alto).bounding_box
    x1 = max(0, round(caja.origin_x - 0.30 * caja.width))
    y1 = max(0, round(caja.origin_y - 0.30 * caja.height))
    x2 = min(ancho, round(caja.origin_x + 1.30 * caja.width))
    y2 = min(alto, round(caja.origin_y + 1.30 * caja.height))
    fila.update({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    recorte = imagen[y1:y2, x1:x2]
    resultado_malla = malla.detect(mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb[y1:y2, x1:x2]),
    ))
    if not resultado_malla.face_landmarks:
        fila["estado"] = "sin_malla"
        fila["preparacion_ms"] = (time.perf_counter() - inicio) * 1000
        return fila, None
    landmarks = resultado_malla.face_landmarks[0]
    puntos = np.array([(p.x, p.y) for p in landmarks[:468]]) * recorte.shape[1::-1]
    ojos = sorted([puntos[[33, 133]].mean(axis=0), puntos[[362, 263]].mean(axis=0)], key=lambda p: p[0])
    boca = sorted(puntos[[61, 291]], key=lambda p: p[0])
    origen = np.array([*ojos, puntos[1], *boca], dtype=np.float32)
    matriz, _ = cv2.estimateAffinePartial2D(origen, PLANTILLA, method=cv2.LMEDS)
    if matriz is None:
        fila["estado"] = "sin_transformacion"
        fila["preparacion_ms"] = (time.perf_counter() - inicio) * 1000
        return fila, None
    alineada = cv2.warpAffine(recorte, matriz, (112, 112))
    transformados = cv2.transform(puntos[None].astype(np.float32), matriz)[0]
    residuo = float(np.sqrt(np.mean(np.sum(
        (cv2.transform(origen[None], matriz)[0] - PLANTILLA) ** 2, axis=1
    ))))
    landmarks_alineados = [
        SimpleNamespace(x=float(p[0]) / 112, y=float(p[1]) / 112)
        for p in transformados
    ]
    fila.update({"estado": "ok", "residuo_alineacion_px": residuo})
    fila["preparacion_ms"] = (time.perf_counter() - inicio) * 1000
    tiempos = {}
    entradas = {"completo": alineada}
    for nombre, extendidas in (("regiones4", False), ("regiones8", True)):
        inicio_geometria = time.perf_counter()
        cajas = extraer_regiones(landmarks_alineados, 112, 112, extendidas=extendidas)
        mascara = np.zeros((112, 112), dtype=np.uint8)
        for rx1, ry1, rx2, ry2 in cajas.values():
            mascara[ry1:ry2, rx1:rx2] = 255
        enmascarada = np.full_like(alineada, 128)
        enmascarada[mascara > 0] = alineada[mascara > 0]
        entradas[nombre] = enmascarada
        tiempos[nombre] = (time.perf_counter() - inicio_geometria) * 1000
        fila[f"{nombre}_cantidad"] = len(cajas)
        fila[f"{nombre}_area"] = float((mascara > 0).mean())
        fila[f"{nombre}_ms"] = tiempos[nombre]
    fila["completo_ms"] = 0.0
    return fila, (entradas, recorte)


def resumen_metricas(scores, etiquetas, umbral):
    pred = scores >= umbral
    reales = etiquetas == 1
    tp = int((pred & reales).sum())
    fp = int((pred & ~reales).sum())
    fn = int((~pred & reales).sum())
    tn = int((~pred & ~reales).sum())
    positivos = scores[reales]
    negativos = np.sort(scores[~reales])
    menor = np.searchsorted(negativos, positivos, side="left")
    igual = np.searchsorted(negativos, positivos, side="right") - menor
    auc = float((menor + igual / 2).sum() / (len(positivos) * len(negativos)))
    n = len(scores)
    p = (tp + tn) / n
    z = 1.96
    centro = (p + z*z/(2*n)) / (1 + z*z/n)
    radio = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return {
        **metricas(scores, etiquetas, umbral),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2*tp / (2*tp + fp + fn) if 2*tp + fp + fn else 0.0,
        "roc_auc": auc, "exactitud_ic95_wilson": [centro-radio, centro+radio],
    }


def evidencias(salida, variante, filas, entradas, pares):
    grupos = {
        "misma_persona": [f for f in filas if f["real"] == f["prediccion"] == 1],
        "personas_distintas": [f for f in filas if f["real"] == f["prediccion"] == 0],
        "errores": [f for f in filas if f["real"] != f["prediccion"]],
    }
    carpeta = salida / "evidencias" / variante
    carpeta.mkdir(parents=True)
    for grupo, seleccion in grupos.items():
        for comienzo in range(0, min(18, len(seleccion)), 6):
            muestra = seleccion[comienzo:comienzo+6]
            lienzo = np.full((170*len(muestra), 920, 3), 250, np.uint8)
            for i, fila in enumerate(muestra):
                a, b, _ = pares[fila["par"]-1]
                y = i*170
                lienzo[y+8:y+136, 8:136] = cv2.resize(entradas[a][variante], (128, 128))
                lienzo[y+8:y+136, 144:272] = cv2.resize(entradas[b][variante], (128, 128))
                lineas = [
                    f"Par {fila['par']} | {variante}",
                    f"A: {Path(a).parent.name} | B: {Path(b).parent.name}",
                    f"LFW: {'misma persona' if fila['real'] else 'personas distintas'}",
                    f"Modelo: {'misma persona' if fila['prediccion'] else 'personas distintas'}",
                    f"Coseno {fila['score']:.4f} | Umbral {fila['umbral']:.4f}",
                    "ACIERTO" if fila["real"] == fila["prediccion"] else "ERROR",
                ]
                color = (20, 130, 20) if fila["real"] == fila["prediccion"] else (20, 20, 210)
                for j, linea in enumerate(lineas):
                    cv2.putText(lienzo, linea, (285, y+23+j*23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.imwrite(str(carpeta / f"{grupo}_{comienzo//6+1:02d}.jpg"), lienzo)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for nombre in ("datos", "blazeface", "facemesh", "modelo", "salida"):
        p.add_argument(f"--{nombre}", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    args.salida.mkdir(parents=True, exist_ok=False)
    conjuntos = {"ajuste": leer(args.datos / "pairsDevTrain.txt"), "prueba": leer(args.datos / "pairsDevTest.txt")}
    fotos_ajuste = {foto for a, b, _ in conjuntos["ajuste"] for foto in (a, b)}
    fotos_prueba = {foto for a, b, _ in conjuntos["prueba"] for foto in (a, b)}
    if fotos_ajuste & fotos_prueba:
        raise ValueError("Las listas de desarrollo comparten imágenes.")
    config_blaze = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(args.blazeface)),
        min_detection_confidence=0.50, min_suppression_threshold=0.30,
    )
    config_mesh = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(args.facemesh)),
        num_faces=1, min_face_detection_confidence=0.30,
        min_face_presence_confidence=0.30, min_tracking_confidence=0.30,
    )
    entradas, registros = {}, {}
    auditoria = args.salida / "auditoria"
    auditoria.mkdir()
    fotos = sorted(fotos_ajuste | fotos_prueba)
    with vision.FaceDetector.create_from_options(config_blaze) as blaze, vision.FaceLandmarker.create_from_options(config_mesh) as mesh:
        for indice, foto in enumerate(fotos):
            imagen = cv2.imread(str(args.datos / "lfw" / foto))
            if imagen is None:
                raise ValueError(f"Imagen ilegible: {foto}")
            fila, preparado = preparar(imagen, blaze, mesh)
            fila["foto"] = foto
            registros[foto] = fila
            if preparado is not None:
                entradas[foto], recorte = preparado
                if indice % 50 == 0 or fila["candidatos"] > 1 or foto.startswith(("Carla_Del_Ponte/", "Dennis_Powell/")):
                    panel = np.full((190, 750, 3), 250, np.uint8)
                    imagenes = [imagen, recorte, *(entradas[foto][v] for v in VARIANTES)]
                    for j, (img, titulo) in enumerate(zip(imagenes, ("Original", "Seleccion", "Completo", "4 regiones", "8 regiones"))):
                        panel[25:165, j*150:j*150+140] = cv2.resize(img, (140, 140))
                        cv2.putText(panel, titulo, (j*150+3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1)
                    cv2.imwrite(str(auditoria / (Path(foto).stem + ".jpg")), panel)
            if (indice+1) % 500 == 0:
                print(f"Preparadas {indice+1}/{len(fotos)}", flush=True)
    campos = sorted({campo for fila in registros.values() for campo in fila})
    escribir_csv(args.salida / "preparacion_por_imagen.csv", [
        {campo: fila.get(campo, "") for campo in campos} for fila in registros.values()
    ])
    disponibles = {foto for foto, fila in registros.items()
                   if fila["estado"] == "ok" and fila["regiones4_cantidad"] == 4 and fila["regiones8_cantidad"] == 8}
    pares_comunes = {nombre: [(a,b,y) for a,b,y in pares if {a,b} <= disponibles] for nombre, pares in conjuntos.items()}
    fotos_comunes = sorted({foto for pares in pares_comunes.values() for a,b,_ in pares for foto in (a,b)})
    red = cv2.dnn.readNetFromONNX(str(args.modelo))
    red.setInput(np.zeros((1,3,112,112), dtype=np.float32))
    for _ in range(10):
        red.forward()
    vectores = {v: {} for v in VARIANTES}
    tiempos = {v: [] for v in VARIANTES}
    rng = np.random.default_rng(42)
    filas_tiempo = []
    for indice, foto in enumerate(fotos_comunes):
        for variante in rng.permutation(VARIANTES):
            imagen = entradas[foto][variante]
            inicio = time.perf_counter()
            tensor = cv2.dnn.blobFromImage(imagen, 1/127.5, (112,112), (127.5,)*3, swapRB=True)
            red.setInput(tensor)
            inicio_forward = time.perf_counter()
            vector = red.forward().reshape(-1).astype(np.float64)
            forward_ms = (time.perf_counter()-inicio_forward)*1000
            norma = np.linalg.norm(vector)
            if not np.isfinite(norma) or norma == 0:
                raise ValueError(f"Embedding inválido: {foto}")
            vectores[variante][foto] = vector/norma
            embedding_ms = (time.perf_counter()-inicio)*1000
            geometria = registros[foto][f"{variante}_ms"]
            total_ms = registros[foto]["preparacion_ms"] + geometria + embedding_ms
            tiempos[variante].append((forward_ms, geometria, total_ms))
            filas_tiempo.append({"foto":foto, "variante":variante, "forward_ms":forward_ms, "entrada_ms":geometria, "pipeline_ms":total_ms})
        if (indice+1) % 1000 == 0:
            print(f"Embeddings {indice+1}/{len(fotos_comunes)}", flush=True)
    escribir_csv(args.salida / "tiempos_por_imagen.csv", filas_tiempo)
    resultados = {}
    for variante in VARIANTES:
        def puntuar(pares):
            return np.array([np.dot(vectores[variante][a], vectores[variante][b]) for a,b,_ in pares]), np.array([y for _,_,y in pares])
        umbral = calibrar(*puntuar(pares_comunes["ajuste"]))
        scores, etiquetas = puntuar(pares_comunes["prueba"])
        filas = [{"par":i+1, "a":a, "b":b, "real":y, "prediccion":int(score>=umbral), "score":float(score), "umbral":umbral}
                 for i, ((a,b,y),score) in enumerate(zip(pares_comunes["prueba"],scores))]
        escribir_csv(args.salida / f"decisiones_{variante}.csv", filas)
        evidencias(args.salida, variante, filas, entradas, pares_comunes["prueba"])
        latencias = np.array(tiempos[variante])[5:]
        resultados[variante] = {
            "umbral":umbral, **resumen_metricas(scores, etiquetas, umbral),
            "forward_mediana_ms":float(np.median(latencias[:,0])),
            "entrada_mediana_ms":float(np.median(latencias[:,1])),
            "pipeline_mediana_ms":float(np.median(latencias[:,2])),
            "pipeline_p95_ms":float(np.percentile(latencias[:,2],95)),
        }
    resumen = {
        "modelo_sha256":sha256(args.modelo), "modelo_bytes":args.modelo.stat().st_size,
        "semilla":42, "opencv_hilos":1, "fotos_originales":len(fotos),
        "fotos_alineadas":len(entradas), "fotos_con_8_regiones":len(disponibles),
        "pares_originales":{k:len(v) for k,v in conjuntos.items()},
        "pares_comunes":{k:len(v) for k,v in pares_comunes.items()},
        "metodo":"Union de cajas semanticas sobre rostro alineado; fondo RGB 128",
        "resultados":resultados,
    }
    (args.salida / "comparacion.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    escribir_csv(args.salida / "comparacion.csv", [{"variante":v, **r} for v,r in resultados.items()])
    print(json.dumps(resumen, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
