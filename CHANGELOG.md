# Changelog

## v0.1.0

First public release. Wan 2.2 TI2V-5B (Q8_0) text-to-video at 832x480, 24 fps on a 4 GB GTX 1050 Ti, on
stable-diffusion.cpp `master-1088-32d516c`.

### English
- Four Pascal (sm_61) patches, bit-identical to the unpatched engine at 17 and 49 frames; at 121 frames/50 steps identical to the engine with patches 0001 and 0004, which matched the unpatched engine at 121 frames/20 steps (fox prompt, seed 42):
  - 0001 conv3d kernel (VAE decode -23%);
  - 0002 Q8_0 matmul tile I=128 (sampling -9.5% to -11.3%);
  - 0003 hand-written attention kernel, internal name `a3` (sampling -4.5% at 17 frames, -8.1% at 49);
  - 0004 resample layer as a conv3d (VAE buffer -32 MB).
- Measured totals: 2 s (49 frames, 20 steps) 1955.6 s stock -> 1584 s patched; 5 s (121 frames, 50 steps) 10981 s with patches 0001 and 0004 -> 9472 s with all four. VRAM peak 2475-2759 MiB.
- Recipe: 832x480, flow-shift 5, cfg 5, euler/simple, seed 42, official negative prompt, 20 steps for 17/49 frames, 50 steps for 121 frames, 128x128 VAE tiles with temporal tiling.
- `scripts/generate.py` and `generate.cmd`: lock-free runner with parameterised paths, optional mp4 assembly (ffmpeg).
- Reference hash lists for the bit-identity check in `tests/reference`, `scripts/verify_frames.py`.
- Documentation: README (English, Turkish), `AGENTS.md` install guide for coding agents, `docs/`.
- Release files: `wan22-pascal-4gb-v0.1.0-win-x64-cuda12.8-sm61.zip` (engine, our patched DLLs, licenses) and `cudart-cuda12.8-win-x64.zip` (NVIDIA CUDA 12.8 runtime DLLs, unmodified, separate zip under NVIDIA's EULA). sha256: engine zip `e23d53eeab5fbe8945db50e927fa8dcdefe8664b85b1ef522c4bc71f94e7f112`, cudart zip `a17da465766934bef0654f4e1a75ce7ad973ac18ab68f972dd111ccf74165377` (also in `SHA256SUMS.txt` on the release page). The Microsoft Visual C++ runtime is not included (link in README).
- License sections added to the READMEs: MIT for our patches (Copyright (c) 2026 alexturkey), Apache-2.0 plus the model card's usage terms for the weights (quoted verbatim), NVIDIA DLLs separate, a Prior work section, and a measured hardware table.
- Known limits: one prompt, one seed, one card; Turbo weights are broken with this engine commit; approximate speed-ups (EasyCache and others) were tried and rejected (`docs/TRIED.md`).

### Türkçe
- Dört Pascal (sm_61) yaması; 17 ve 49 karede yamasız motorla bit-bit aynı; 121 kare/50 adımda 0001 ve 0004 yamalı motorla aynı, o motor da 121 kare/20 adımda yamasız motorla aynı (tilki istemi, tohum 42):
  - 0001 conv3d çekirdeği (VAE çözme -%23);
  - 0002 Q8_0 matris çarpım karosu I=128 (örnekleme -%9,5 ile -%11,3);
  - 0003 elle yazılmış dikkat çekirdeği, iç adı `a3` (örnekleme 17 karede -%4,5, 49 karede -%8,1);
  - 0004 resample katmanı conv3d olarak (VAE tamponu -32 MB).
- Ölçülmüş toplamlar: 2 sn (49 kare, 20 adım) orijinal 1955,6 sn -> yamalı 1584 sn; 5 sn (121 kare, 50 adım) 0001 ve 0004 yamalarıyla 10981 sn -> dört yamayla 9472 sn. Ekran kartı belleği tepesi 2475-2759 MiB.
- Tarif: 832x480, flow-shift 5, cfg 5, euler/simple, tohum 42, resmî negatif istem, 17/49 karede 20 adım, 121 karede 50 adım, 128x128 VAE karoları ve zamansal karolama.
- `scripts/generate.py` ve `generate.cmd`: kilitsiz, yolları parametreli çalıştırıcı; ffmpeg varsa mp4 birleştirme.
- Bit-aynılık denetimi için `tests/reference` özet listeleri ve `scripts/verify_frames.py`.
- Belgeler: README (İngilizce, Türkçe), kodlama ajanları için `AGENTS.md` kurulum rehberi, `docs/`.
- Sürüm dosyaları: `wan22-pascal-4gb-v0.1.0-win-x64-cuda12.8-sm61.zip` (motor, yamalı DLL'ler, lisanslar) ve `cudart-cuda12.8-win-x64.zip` (NVIDIA CUDA 12.8 çalışma kitaplıkları, değiştirilmemiş, NVIDIA EULA'sı altında ayrı zip). sha256: motor zip `e23d53eeab5fbe8945db50e927fa8dcdefe8664b85b1ef522c4bc71f94e7f112`, cudart zip `a17da465766934bef0654f4e1a75ce7ad973ac18ab68f972dd111ccf74165377` (sürüm sayfasındaki `SHA256SUMS.txt` içinde de). Microsoft Visual C++ çalışma zamanı pakette yok (bağlantı README'de).
- README'lere lisans bölümleri eklendi: yamalarımız MIT (Copyright (c) 2026 alexturkey), ağırlıklar Apache-2.0 ve model kartının kullanım şartı (aynen alıntı), NVIDIA DLL'leri ayrı, Önceki çalışmalar bölümü ve ölçülmüş donanım tablosu.
- Bilinen sınırlar: tek istem, tek tohum, tek kart; Turbo ağırlıkları bu motor sürümünde bozuk; yaklaşık hızlandırmalar (EasyCache vb.) denendi ve reddedildi (`docs/TRIED.md`).
