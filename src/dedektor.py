# -*- coding: utf-8 -*-
"""
Model yükleme, cihaz seçimi ve tek kare çıkarımı.
detect.py ve eval.py aynı sınıfı kullanır; böylece canlı ölçüm ile test seti
ölçümü birebir aynı çıkarım yolundan geçer.

İki arka uç var:
  - Ultralytics (PyTorch): CUDA veya CPU
  - ONNX Runtime DirectML: AMD/Intel GPU (opsiyonel, CIHAZ="dml")
"""
import ast
import time

import numpy as np

import config


def _torch_cihazi(istenen):
    """'auto'/'cuda'/'cpu' isteğini gerçek PyTorch cihazına çevirir."""
    import torch
    cuda_var = torch.cuda.is_available()
    if istenen == "cuda" and not cuda_var:
        print("[UYARI] CUDA istendi ama bulunamadı, CPU kullanılacak.")
        return "cpu"
    if istenen in ("auto", "cuda") and cuda_var:
        return "cuda:0"
    return "cpu"


def _dml_var_mi():
    """onnxruntime-directml kurulu ve DirectML sağlayıcısı görünüyor mu?"""
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "DmlExecutionProvider" in ort.get_available_providers()


class Dedektor:
    """
    infer(kare) -> (tespitler, cikarim_ms)
    tespit = {"sinif": str, "sinif_id": int, "guven": float, "kutu": (x1, y1, x2, y2)}
    Sadece config.HEDEF_SINIFLAR içindeki sınıflar döner.
    cikarim_ms: ön işleme + model + son işleme dahil duvar saati süresi.
    """

    def __init__(self, cihaz=None, min_guven=None, model_dosyasi=None):
        self.min_guven = config.MIN_LOG_GUVEN if min_guven is None else min_guven
        istenen = (cihaz or config.CIHAZ).lower()
        if istenen == "auto":
            # CUDA yoksa AMD/Intel GPU için DirectML'i dene, o da yoksa CPU
            import torch
            if not torch.cuda.is_available() and _dml_var_mi():
                istenen = "dml"
        self.model_dosyasi = model_dosyasi or config.MODEL_DOSYASI
        pt_yolu = config.MODEL_KLASORU / self.model_dosyasi
        if not pt_yolu.exists():
            raise FileNotFoundError(
                f"Model dosyası bulunamadı: {pt_yolu}\n"
                f"'{self.model_dosyasi}' dosyasını models/ klasörüne elle kopyalayın."
            )

        self.arka_uc = None
        if istenen == "dml":
            if _dml_var_mi():
                self._dml_hazirla(pt_yolu)
            else:
                print("[UYARI] DirectML istendi ama onnxruntime-directml bulunamadı; "
                      "CPU'ya düşülüyor.")
                istenen = "cpu"
        if self.arka_uc is None:
            self._torch_hazirla(pt_yolu, istenen)

        # Hedef sınıf adlarını model sınıf numaralarına çevir
        ad_to_id = {ad: i for i, ad in self.sinif_adlari.items()}
        self.hedef_idler = []
        if len(self.sinif_adlari) == 1:
            # Tek sınıflı model (örn. 'canli'): o sınıfın kendisi hedeftir
            self.hedef_idler = list(self.sinif_adlari)
        else:
            for ad in config.HEDEF_SINIFLAR:
                if ad in ad_to_id:
                    self.hedef_idler.append(ad_to_id[ad])
                else:
                    print(f"[UYARI] Hedef sınıf '{ad}' modelde yok, yok sayılıyor.")
        if not self.hedef_idler:
            raise ValueError("Hiçbir hedef sınıf modelde bulunamadı (config.HEDEF_SINIFLAR).")

        print(f"[BİLGİ] Arka uç : {self.arka_uc}")
        print(f"[BİLGİ] Cihaz   : {self.cihaz_aciklama}")
        print(f"[BİLGİ] Hedefler: {[self.sinif_adlari[i] for i in self.hedef_idler]}")

    # ------------------------------------------------------------ PyTorch yolu
    def _torch_hazirla(self, pt_yolu, istenen):
        from ultralytics import YOLO
        self.model = YOLO(str(pt_yolu))
        self.cihaz = _torch_cihazi(istenen)
        self.yarim = config.YARIM_HASSASIYET and self.cihaz.startswith("cuda")
        self.sinif_adlari = dict(self.model.names)
        self.arka_uc = "ultralytics-pytorch"
        if self.cihaz.startswith("cuda"):
            import torch
            self.cihaz_aciklama = f"CUDA ({torch.cuda.get_device_name(0)})"
        else:
            self.cihaz_aciklama = "CPU"
        if self.yarim:
            self.cihaz_aciklama += " FP16"

    def _torch_infer(self, kare):
        ek = {"half": True} if self.yarim else {}   # yeni sürümlerde 'half' uyarı basıyor
        sonuc = self.model.predict(
            kare, imgsz=config.GORUNTU_BOYUTU, conf=self.min_guven,
            classes=self.hedef_idler, device=self.cihaz, verbose=False, **ek,
        )[0]
        kutular = sonuc.boxes
        # .cpu() GPU'yu senkronlar; böylece ölçülen süre gerçek süredir
        xyxy = kutular.xyxy.cpu().numpy()
        guven = kutular.conf.cpu().numpy()
        sinif = kutular.cls.cpu().numpy().astype(int)
        return xyxy, guven, sinif

    # ------------------------------------------------------------ DirectML yolu
    def _dml_hazirla(self, pt_yolu):
        import onnxruntime as ort
        onnx_yolu = pt_yolu.with_suffix(".onnx")
        # ONNX sabit giriş boyutlu; istenen boyut farklıysa o boyuta ayrı kopya üretilir
        if onnx_yolu.exists():
            sekil = ort.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"]
                                         ).get_inputs()[0].shape
            if isinstance(sekil[-1], int) and sekil[-1] != config.GORUNTU_BOYUTU:
                import shutil
                pt_yolu = pt_yolu.with_name(f"{pt_yolu.stem}_{config.GORUNTU_BOYUTU}.pt")
                shutil.copy2(pt_yolu.with_name(self.model_dosyasi), pt_yolu)
                onnx_yolu = pt_yolu.with_suffix(".onnx")
        # .pt dosyası değiştiyse (örn. yeni eğitilmiş ağırlık) eski .onnx kullanılmasın
        if not onnx_yolu.exists() or onnx_yolu.stat().st_mtime < pt_yolu.stat().st_mtime:
            # Tek seferlik dışa aktarım (onnx paketi gerekir). Ağırlık indirilmez,
            # models/ altındaki .pt dosyasından üretilir.
            print(f"[BİLGİ] {onnx_yolu.name} yok, {pt_yolu.name} dosyasından üretiliyor...")
            from ultralytics import YOLO
            YOLO(str(pt_yolu)).export(format="onnx", imgsz=config.GORUNTU_BOYUTU)
        self.oturum = ort.InferenceSession(
            str(onnx_yolu), providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        self.giris_adi = self.oturum.get_inputs()[0].name
        meta = self.oturum.get_modelmeta().custom_metadata_map
        if "names" in meta:
            self.sinif_adlari = {int(k): v for k, v in ast.literal_eval(meta["names"]).items()}
        else:
            from ultralytics import YOLO
            self.sinif_adlari = dict(YOLO(str(pt_yolu)).names)
        aktif = self.oturum.get_providers()
        self.arka_uc = "onnxruntime"
        self.cihaz_aciklama = ("DirectML (GPU)" if aktif and aktif[0] == "DmlExecutionProvider"
                               else "CPU (DirectML açılamadı)")

    def _letterbox(self, kare):
        """Oranı koruyarak GORUNTU_BOYUTU kareye sığdır, kenarları gri (114) doldur."""
        s = config.GORUNTU_BOYUTU
        h, w = kare.shape[:2]
        r = min(s / h, s / w)
        yeni_w, yeni_h = int(round(w * r)), int(round(h * r))
        import cv2
        kucuk = cv2.resize(kare, (yeni_w, yeni_h), interpolation=cv2.INTER_LINEAR)
        tuval = np.full((s, s, 3), 114, dtype=np.uint8)
        dx, dy = (s - yeni_w) // 2, (s - yeni_h) // 2
        tuval[dy:dy + yeni_h, dx:dx + yeni_w] = kucuk
        blob = tuval[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob), r, dx, dy

    def _klasik_coz(self, p, nms_iou=0.45):
        """(4+sınıf, N) çıktısını sınıf bazlı NMS ile (M, 6) x1,y1,x2,y2,güven,sınıf yapar."""
        import cv2
        p = p.T
        skor = p[:, 4:]
        sinif = skor.argmax(1)
        guven = skor[np.arange(len(p)), sinif]
        m = (guven >= self.min_guven) & np.isin(sinif, self.hedef_idler)
        p, sinif, guven = p[m], sinif[m], guven[m]
        if len(p) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        xywh = np.stack([cx - w / 2, cy - h / 2, w, h], 1)
        secilen = cv2.dnn.NMSBoxesBatched(xywh.tolist(), guven.tolist(), sinif.tolist(),
                                          self.min_guven, nms_iou)
        secilen = np.array(secilen, dtype=int).reshape(-1)
        x1, y1 = xywh[secilen, 0], xywh[secilen, 1]
        return np.stack([x1, y1, x1 + xywh[secilen, 2], y1 + xywh[secilen, 3],
                         guven[secilen], sinif[secilen]], 1).astype(np.float32)

    def _dml_infer(self, kare):
        blob, r, dx, dy = self._letterbox(kare)
        cikti = self.oturum.run(None, {self.giris_adi: blob})[0]
        if cikti.ndim == 3 and cikti.shape[2] == 6:
            # Uçtan uca çıktı: (1, 300, 6) = x1, y1, x2, y2, güven, sınıf (NMS gerekmez)
            d = cikti[0]
        elif cikti.ndim == 3 and cikti.shape[1] < cikti.shape[2]:
            # Klasik çıktı: (1, 4+sınıf, N) = cx, cy, w, h, sınıf skorları -> NMS gerekir
            d = self._klasik_coz(cikti[0])
        else:
            raise RuntimeError(f"Beklenmeyen ONNX çıktı biçimi {cikti.shape}.")
        d = d[d[:, 4] >= self.min_guven]
        d = d[np.isin(d[:, 5].astype(int), self.hedef_idler)]
        xyxy = d[:, :4].copy()
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - dx) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - dy) / r
        h, w = kare.shape[:2]
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        return xyxy, d[:, 4], d[:, 5].astype(int)

    # ------------------------------------------------------------ Ortak
    def infer(self, kare):
        t0 = time.perf_counter()
        if self.arka_uc == "onnxruntime":
            xyxy, guven, sinif = self._dml_infer(kare)
        else:
            xyxy, guven, sinif = self._torch_infer(kare)
        cikarim_ms = (time.perf_counter() - t0) * 1000.0
        tespitler = [
            {"sinif": self.sinif_adlari[int(c)], "sinif_id": int(c),
             "guven": float(g), "kutu": tuple(float(v) for v in k)}
            for k, g, c in zip(xyxy, guven, sinif)
        ]
        return tespitler, cikarim_ms

    def isinma(self, n=3):
        """İlk çıkarımlar (model yükleme, CUDA başlatma) yavaştır; ölçüme katılmaz."""
        bos = np.zeros((config.KAMERA_YUKSEKLIK, config.KAMERA_GENISLIK, 3), dtype=np.uint8)
        sureler = [self.infer(bos)[1] for _ in range(n)]
        print(f"[BİLGİ] Isınma ({n} çıkarım, ölçüme dahil değil): "
              + ", ".join(f"{s:.1f} ms" for s in sureler))

    def bilgi(self):
        """ayarlar.json'a yazılacak özet."""
        b = {"model_dosyasi": self.model_dosyasi, "arka_uc": self.arka_uc,
             "cihaz": self.cihaz_aciklama,
             "hedef_siniflar": [self.sinif_adlari[i] for i in self.hedef_idler]}
        try:
            import ultralytics
            b["ultralytics_surum"] = ultralytics.__version__
        except ImportError:
            pass
        return b
