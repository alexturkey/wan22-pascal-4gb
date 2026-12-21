**Türkçe** · [English](README.md)

# wan22-pascal-4gb

**4 GB'lık GTX 1050 Ti'de Wan 2.2 ile yazıdan video.** Tekrarlanabilir bir tarif, [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
için bit-bit aynı sonuç veren dört Pascal yaması ve her seçimin arkasındaki ölçümler. 5 saniyelik 832x480 klip (121 kare, 24 fps)
4 GB'lık Pascal kartta bellek hatası olmadan ve kaliteden ödün vermeden çıkar: bizim denetimlerimizde (tek istem, tek tohum, tek kart; bkz. Sınırlar) hızlandırmalar tek bir pikseli bile değiştirmedi.

- **Kimin için:** eski 4 GB Pascal kartı (hesaplama yeteneği 6.1) olanlar. Yalnız GTX 1050 Ti'da ölçüldü; diğer GTX 10xx kartlar denenmedi.
  Kodlama ajanları için de: [`AGENTS.md`](AGENTS.md) adım adım izlenebilen kurulum tarifidir.
- **Ne elde edersiniz:** Wan 2.2 TI2V-5B (Q8_0), 832x480, 24 fps, 2 sn (49 kare) ya da 5 sn (121 kare); ekran kartı belleği tepesi 2,4-2,7 GiB (ölçülen 2475-2759 MiB).
- **Bedeli:** süre. Bu kartta 2 sn yaklaşık 26 dakika, 5 sn yaklaşık 158 dakika sürer. Hızı kaliteyle satın almadık (aşağıya bakın).

[Yapay zekâ ajanları için kurulum](AGENTS.md) · [Yolculuk](docs/JOURNEY.md) · [Denenen ve bırakılanlar](docs/TRIED.md) · [Derleme](docs/BUILD.md) · [Modeller](docs/MODELS.md) · [İstemler](docs/PROMPTS.md) · [CUDA çekirdekleri](docs/CUDA_KERNELS.md) · [VAE](docs/VAE.md) · [Açık işler](docs/OPEN_WORK.md)

Belgelerin çoğu İngilizcedir (ajanlar okusun diye); bu sayfa Türkçe özetin tamamıdır.

## Örnek

![2 saniyelik örnek: karda kızıl tilki](docs/assets/example_fox_2s.gif)

[Tam kalite mp4](docs/assets/example_fox_2s.mp4) · istem: `A red fox walking through fresh snow in a pine forest at golden hour, cinematic lighting, shallow depth of field`
(tohum 42, 49 kare, 20 adım; kareler [`tests/reference`](tests/reference) içinde özet değerleriyle (sha256) denetlenir).

**Yapay zekâ ile üretilmiş video (AI-generated).** Wan 2.2 TI2V-5B ile bu tarifle üretildi. Tarifin bir ölçümü olarak gösteriliyor; çıktının nerede kullanılabileceği hakkında bir iddia değildir ([Lisans](#lisans)).

## Nereden nereye (ölçülmüş)

Tek istem, tohum 42, tek kart (GTX 1050 Ti 4 GB), Windows, CUDA 12.8 derlemesi. Süreler metin kodlama, örnekleme ve VAE çözmeyi içerir.
Kaynak: [`docs/JOURNEY.md`](docs/JOURNEY.md) içindeki koşu özetleri. "ölçülmedi" o koşuyu yapmadığımız demektir, sıfır demek değildir.

| Motor | 2 sn (49 kare, 20 adım) | 5 sn (121 kare, 50 adım) |
|---|---|---|
| Orijinal stable-diffusion.cpp `master-1088-32d516c` | 1955,6 sn (32,6 dk) | ölçülmedi |
| + yama 0001, 0004 (conv3d, resample) | 1780 sn (29,7 dk) | 10981 sn (183 dk) |
| + yama 0002 (Q8_0 matris çarpım karosu) | 1675 sn (27,9 dk) | ölçülmedi |
| + yama 0003 (elle yazılmış dikkat çekirdeği) | **1584 sn (26,4 dk)** | **9472 sn (157,9 dk)** |

- 2 sn: orijinale göre -%19. 5 sn: 0001 ve 0004 yamalı motora göre -%13,7. Ölçülen her satırda piksel aynıdır: kareler bayt bayt aynıdır (5 sn'de orijinal motorun kendi koşusu ölçülmedi; 121 karede son motor 50 adımda 0001+0004 motoruyla, 0001+0004 motoru da 20 adımda yamasız motorla aynı çıktı).
- 17 kare (doğrulama koşusu, 20 adım): orijinal 696,7 sn, dört yamayla 588,4 sn (-%15,5).
- 5 sn için neden 50 adım: 121 karede 20 adım resmin üstünde nokta ağı deseni üretti (orijinal motor da bayt bayt aynısını üretir).
  Resmî 50 adım temiz çıkar. 49 karede 20 adım yeterlidir. Karşılaştırma için: 121 kare 20 adım orijinalde 5735 sn, yamalıda 5296 sn sürdü, ama bu çıktı kullanılamaz.
- Bellek: ekran kartı tepesi 2475 MiB (121 kare) ile 2759 MiB (49 kare) arası, toplam 4096 MiB; ortak sistem belleğine taşma gözlenmedi.
  Motor süreci 121 karede yaklaşık 7,1 GiB (ölçülen 7262 MiB) sistem belleği kullanır; diğer ağır programları kapatın.
- Model dosyaları dönen (HDD) diskteyken ilk örnekleme adımı 329 sn sürmüştü; NVMe'de bu sorun yok. Modelleri NVMe'ye koyun.
- Uzun koşuda saat: ortanca 1657 MHz, en çok 75 C; görülen tek kısma nedeni güç sınırı.

## Donanım (ölçülmüş)

Bunu gösteriş için değil, öğrendiklerimi paylaşmak için yazıyorum: kart mütevazı, mesele de bu. Aşağıdaki değerler 5 saniyelik koşu (121 kare, 50 adım)
sırasında makineden okundu; kartın yayımlanmış mimari bilgileri dışında tahmin yok (onlar işaretli).

| Ne | Değer |
|---|---|
| Ekran kartı | GTX 1050 Ti (dizüstü), Pascal, hesaplama yeteneği 6.1 (sm_61) |
| Kart mimarisi (yayımlanmış bilgi) | 6 SM, 768 CUDA çekirdeği, 128 bit yolda 4 GB GDDR5 (yaklaşık 112 GB/sn), 1 MB L2, tensor çekirdeği yok |
| İşlemci | Intel Core i7-7700HQ (2017 dizüstü sınıfı) |
| Ekran kartı belleği, 5 sn koşuda tepe | 4096 MiB'ın 2475 MiB'ı |
| Ekran kartı saati, 5 sn koşuda | ortanca 1657 MHz |
| Ekran kartı ısısı, tepe | 75 C (görülen tek kısma nedeni güç sınırı) |
| Sistem RAM'i, motor sürecinin tepesi | 121 karede yaklaşık 7,1 GiB (ölçülen 7262 MiB) |
| 121 karede örnekleme adımı başına süre | yaklaşık 159 sn (örnekleme 7961 sn / 50 adım; toplam 157,9 dk) |
| 121 karede dikkat hesabı verimi | orijinal ggml çekirdeği yaklaşık 1,04 TFLOPS, elle yazdığımız çekirdek yaklaşık 1,24 TFLOPS |

Süreler aynı dört yamanın geliştirme derlemesiyle ölçüldü. Yayınlanan sürüm derlemesi bu repodan yeniden derlendi ve 17 ile 49
karede bayt bayt aynı çıktı (örnekleme 313,73 sn ve 941,59 sn); 121 kare koşusu onunla tekrarlanmadı.

Başka kartlar, sürücüler ve derleyiciler ölçülmedi.

## Nasıl başardık

1. **Önce sığdır.** Q8_0 difüzyon modeli, Q5_K_M metin kodlayıcı işlemci/disk üzerinde, VAE 128x128 karolarla ve zamansal karolamayla çözülür. 192 genişlikte karolar 4 GB'a sığmaz.
2. **Yalnız çalışan değil, doğru görünen ayarı seç.** 832x480 (512x288 aşırı doygun çıktı), flow-shift 5, resmî Çince negatif istem ve 121 kare için 50 adım.
3. **Tek piksel değiştirmeden hızlandır.** Dört yama, [`patches/`](patches) içindeki dosya numaralarıyla:
   - `0001` Pascal için conv3d çekirdeği (VAE çözme -%23);
   - `0002` sm_61 için Q8_0 matris çarpım karo boyutu (örnekleme -%9,5 ile -%11,3);
   - `0003` elle yazılmış Pascal dikkat çekirdeği (örnekleme 17 karede -%4,5, 49 karede -%8,1). Desteklenen şekil dışındaki çağrılar orijinal ggml'e düşer. İç adı `a3`'tür (dosya adındaki `fattn-tile-a3` ve karşılaştırma için kapatan `WAN_A3_ORIG=1` anahtarı bu yüzden);
   - `0004` resample katmanını conv3d olarak ifade etmek (VAE tamponu -32 MB).
4. **Bit-aynılık kuralı.** Bir yama tarife ancak çözülmüş karelerin özet değerleri o yama olmadan çalışan motorunkiyle birebir aynıysa girer:
   17/17 ve 49/49 kare yamasız motora karşı; 121 karede (50 adım) son motor 0001 ve 0004 yamalı motora karşı, o motor da
   121 karede (20 adım) yamasız motorla aynı çıktı. Özet listeleri [`tests/reference`](tests/reference) içindedir; kendi koşunuzu şöyle denetleyin:
   `python scripts/verify_frames.py <kare_klasörü> tests/reference/frames_49.sha256`.
5. **Yaklaşık hızlandırmalar denendi ve reddedildi.** Önbellek/adım atlama (EasyCache) 17 karede tüm kare ölçütünde iyi görünmüştü
   (PSNR 36,5) ama en kötü bölge 28,9 dB'ye düştü; 49 karede tilkinin yüzü bulanıklaştı, hayalet görüntü çıktı. Damıtılmış Turbo ağırlıkları bu motor
   sürümünde bozuk, soyut dokular verdi. Daha az adım, başka VAE çözücü (TAE) ve daha büyük VAE karoları ya kaliteyi bozdu ya da sığmadı.
   Gerekçeler ve sayılar [`docs/TRIED.md`](docs/TRIED.md) içinde. Bunlardan birini eklerseniz yalnız kalırsınız: bu tarif aynı pikseli vaat eder.

## Hızlı başlangıç (Windows)

Gerekenler: 4 GB veya üstü NVIDIA kart (denenen: GTX 1050 Ti), CUDA 12.8'i destekleyen sürücü, Python 3.10+, modeller için yaklaşık 12 GB boş disk, en az 8 GB boş RAM, modeller için NVMe disk, ffmpeg (isteğe bağlı, mp4 için).

**En kısa yol: [Releases sayfasındaki](https://github.com/alexturkey/wan22-pascal-4gb/releases/tag/v0.1.0) hazır motor.** Derleyici gerekmez.

1. **İki zip indirin** ([v0.1.0 sürümü](https://github.com/alexturkey/wan22-pascal-4gb/releases/tag/v0.1.0)):
   - `wan22-pascal-4gb-v0.1.0-win-x64-cuda12.8-sm61.zip`: `sd-cli.exe`, yamalı DLL'lerimiz ve lisans dosyaları.
   - `cudart-cuda12.8-win-x64.zip`: NVIDIA'nın CUDA 12.8 çalışma kitaplıkları (cudart, cublas, cublasLt), değiştirilmemiş; NVIDIA'nın dosyaları olduğu için ayrı zip'te ([Lisans](#lisans)).
   - sha256: motor zip `e23d53eeab5fbe8945db50e927fa8dcdefe8664b85b1ef522c4bc71f94e7f112`; cudart zip `a17da465766934bef0654f4e1a75ce7ad973ac18ab68f972dd111ccf74165377`. Açmadan önce denetleyin (`certutil -hashfile <dosya> SHA256`).

   İkisini aynı klasöre açın, örneğin `<BIN_DIR>`.
2. **Microsoft Visual C++ çalışma zamanı** (yoksa): Microsoft'tan [`vc_redist.x64.exe`](https://aka.ms/vs/17/release/vc_redist.x64.exe) kurun. Biz dağıtmıyoruz.
3. **Modeller** (yaklaşık 10,9 GB; sabitlenmiş sürüm ve sha256 [`models.lock.json`](models.lock.json) içinde, anlatım [`docs/MODELS.md`](docs/MODELS.md)).
4. **Üret**:

```powershell
python scripts\generate.py --models-dir <MODELS_DIR> --sd-cli <BIN_DIR>\sd-cli.exe `
  --prompt "A red fox walking through fresh snow in a pine forest at golden hour" --frames 49
```

**İkinci yol: kendiniz derleyin**, [`docs/BUILD.md`](docs/BUILD.md) ile (`scripts/build_windows.cmd`); sonra 4. adımda kendi `sd-cli.exe`'nizi kullanın. Yamaları değiştirmek isterseniz ya da hazır motor sisteminizde çalışmazsa işe yarar.

`--frames 17` yaklaşık 10 dakikalık bir kontrol koşusudur, `49` 2 sn, `121` 5 sn'dir (betik sırayla 20, 20 ve 50 adımı kendisi seçer). Kareler
`output\<zaman>_<N>f\` klasörüne `frame_000.png ...` olarak yazılır; ffmpeg PATH'teyse ayrıca `video.mp4` çıkar. Betik GPU kilidi koymaz: aynı anda tek iş çalıştırın,
5 sn'lik işi ayrık (kapanan bir konsola bağlı olmayan) süreçle başlatın ve koşu sürerken tarayıcı açmayın (RAM'i tüketir).

Doğrulama: `python scripts\verify_frames.py output\<koşu> tests\reference\frames_49.sha256` (yalnız tilki istemi, tohum 42, varsayılan ayarlar için geçerlidir).

## Sınırlar (güvenmeden önce okuyun)

- **Tek istem, tek tohum, tek kart** (GTX 1050 Ti 4 GB), Windows, CUDA 12.8, MSVC derlemesiyle ölçüldü. Başka istemler başka adım sayısı isteyebilir; başka ekran kartı, sürücü ya da derleyici baytları değiştirebilir, özet denetimini yeniden çalıştırın.
- Yalnız Wan 2.2 TI2V-5B (Q8_0) ölçüldü. 14B modeller, Apple Silicon ve Linux ölçülmedi ve iddia edilmiyor.
- Turbo (damıtılmış) ağırlıklar bu sd.cpp sürümünde bozuk çıktı verir; kullanmayın.
- 5 sn yaklaşık 2,6 saat sürer. Maliyet örneklemededir (121 karede adım başına yaklaşık 159 sn).
- Yamalar tek bir üst sürüme (`master-1088-32d516c`, bkz. `patches/base.lock`) bağlıdır. Daha yeni sürümlerde yeniden uyarlama gerekebilir.
- Bitmemiş fikirler dürüstçe [`docs/OPEN_WORK.md`](docs/OPEN_WORK.md) içinde.

## Önceki çalışmalar

Wan 2.2'yi küçük karta getiren ilk kişi biz değiliz, öyle de demiyoruz. Bulabildiğimiz kadarıyla öncekiler ve en yakınlar şunlar:

- **Wan 2.2 5B'yi 4 GB kartta Turbo (damıtılmış) ağırlıklarla çalıştırmak:** [`hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF`](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF) model kartı "eski bir 4GB GPU ile gayet kullanılabilir" diyor ve bir [r/StableDiffusion gönderisine](https://www.reddit.com/r/StableDiffusion/comments/1pf7986/i_did_all_this_using_4gb_vram_and_16_gb_ram/) bağlanıyor ("4GB VRAM ve 16 GB RAM", ComfyUI, 4 adım). Reddit gönderisini kendimiz açamadık (erişim engelliydi), yalnız model kartından biliyoruz.
- **Wan 2.2 14B'yi GTX 1050 Ti'da çalıştırmak:** [chimolog.co](https://chimolog.co/bto-gpu-wan22-specs/) (2025-08), hızlandırıcı LoRA'lı I2V-A14B Q6_K ile 416x416, 81 kare, ComfyUI'de yaklaşık 70 dakika bildiriyor.
- **ggml CUDA conv3d:** leejet'in [llama.cpp PR #29137](https://github.com/ggml-org/llama.cpp/pull/29137) çalışması (2026-09-24); öncesinde [#16948](https://github.com/ggml-org/llama.cpp/pull/16948) ve [#17255](https://github.com/ggml-org/llama.cpp/pull/17255). Pascal conv3d'mizi #29137 ile 1050 Ti'da karşılaştırmadık.
- **ggml'de Pascal flash-attention:** ggml'in Pascal'da çalışan kendi karo çekirdeği zaten var; bizimki birkaç şekil için elle yazılmış bir alternatif, ilk değil.

Baktığımız kadarıyla bulamadıklarımız: tam modeli 4 GB'lık Pascal kartta resmî 50 adım, 121 kare, Turbo ya da adım kısaltma olmadan çalıştıran, süresi ölçülmüş ve her hızlandırmanın çıktıyı değiştirmediği kare kare (sha256) denetlenmiş bir tarif. Bu depo bunu ekliyor. Kaçırdığımız önceki bir çalışmayı biliyorsanız lütfen bir sorun (issue) açın, buraya ekleyelim.

## Lisans

- **Yamalarımız ve betiklerimiz:** MIT, Copyright (c) 2026 alexturkey ([`LICENSE`](LICENSE)).
- **stable-diffusion.cpp** (leejet) ve **ggml:** MIT. Lisans metinleri ve motora derlenen diğer üçüncü taraf kodların bildirimleri [`licenses/`](licenses) ve [`THIRD_PARTY.md`](THIRD_PARTY.md) içinde. Motor derlemesi leejet'in ggml çatalını kullanır.
- **Model ağırlıkları (Wan 2.2 TI2V-5B):** Apache-2.0 ve **bu depoda yoktur**, yalnızca sabitlenmiş indirme bağlantıları vardır. Model kartı ayrıca kullanım şartı koyar. Wan2.2-TI2V-5B model kartından aynen (İngilizce):

  > "We claim no rights over the your generated contents, granting you the freedom to use them while ensuring that your usage complies with the provisions of this license. You are fully accountable for your use of the models, which must not involve sharing any content that violates applicable laws, causes harm to individuals or groups, disseminates personal information intended for harm, spreads misinformation, or targets vulnerable populations."

  Yani model sahibi, bu şartlara uymanız koşuluyla üretilen videolarda hak iddia etmiyor. Bu cümlenin Apache-2.0'ın ötesinde ek bir hukuki bağlayıcılığı olup olmadığını ve yapay zekâ çıktısının sizin ülkenizde kime ait olduğunu bilmiyoruz; kendiniz denetleyin.
- **NVIDIA CUDA çalışma kitaplıkları** (cudart, cublas, cublasLt) NVIDIA'nındır ve **MIT kapsamında değildir**. Ayrı bir zip olarak (`cudart-cuda12.8-win-x64.zip`), değiştirilmeden, NVIDIA CUDA Toolkit EULA'sının (Ek A) yeniden dağıtım şartlarıyla sunulur. NVIDIA'nın [EULA](https://docs.nvidia.com/cuda/eula/index.html) metnini okuyun.
- **Microsoft Visual C++ çalışma zamanı:** pakette yok. Microsoft'tan `vc_redist.x64` kurun ([bağlantı](https://aka.ms/vs/17/release/vc_redist.x64.exe)).
- Negatif istem Wan 2.2 yapılandırmasındaki (`shared_config.py`, Apache-2.0) resmî metindir.
- ffmpeg pakette yok; isteğe bağlıdır, kendiniz kurarsınız.

Bu proje Alibaba/Wan-AI, leejet ya da NVIDIA ile bağlantılı değildir ve resmî bir Wan sürümü değildir. Ürettiğiniz videoları yapay zekâ ürünü olarak etiketleyin ([ETHICS.md](ETHICS.md)).
