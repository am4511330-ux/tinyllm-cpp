# TinyLLM

Öğrenme amacıyla C++17 ile sıfırdan geliştirilen küçük, decoder-only Transformer dil modeli ve eğitim motoru.

> **Durum:** Bu proje deneysel bir eğitim motorudur; eğitilmiş model içermez ve ChatGPT benzeri bir asistan değildir. İlk model yapılandırması küçüktür. Anlamlı sonuçlar, kullanım hakkı uygun veri ve yeterli eğitim gerektirir.

## Özellikler

- C++17 Transformer, byte-level BPE tokenizer ve Türkçe/İngilizce metin ile C++/Python kodu için özel etiketler.
- CPU/OpenMP üzerinde eğitim ve metin üretimi.
- İsteğe bağlı Vulkan dense-forward backend'i; desteklenen AMD, Intel ve NVIDIA GPU'larını kullanabilir. Attention ve optimizer mevcut prototipte CPU'da çalışır.
- İsteğe bağlı NVIDIA CUDA backend'i.
- Eğitim/doğrulama belgelerini ayırma, tam tekrarları çıkarma ve AdamW optimizer durumuyla checkpoint'ten devam etme.
- CMake tabanlı derleme ve testler.

## Gereksinimler

- C++17 derleyicisi ve CMake 3.20+
- Windows'ta Visual Studio C++ iş yükü; Linux'ta desteklenen bir C++ derleyicisi
- Vulkan hızlandırması için Vulkan SDK, Vulkan uyumlu compute GPU ve `glslc`
- CUDA hızlandırması için uyumlu NVIDIA CUDA Toolkit ve derleme araçları

CPU derlemesi Vulkan ve CUDA kurmadan çalışır.

## Derleme ve test

Windows PowerShell'de, Visual Studio Developer PowerShell kullanarak:

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Vulkan compute backend'ini etkinleştirmek için:

```powershell
cmake -S . -B build -DTINYLLM_ENABLE_VULKAN=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Vulkan SDK'nin `VULKAN_SDK` ortam değişkeninde tanımlı olması önerilir. Vulkan SDK veya `glslc` bulunamazsa CMake CPU fallback'i korur.

## Kullanım

Örnek komutlar, Visual Studio'nun Release çıktısını kullanır:

```powershell
.\build\Release\tinyllm.exe --help
.\build\Release\tinyllm.exe --init-checkpoint .\model.bin
.\build\Release\tinyllm.exe --checkpoint .\model.bin --prompt "Merhaba" --tokens 32
```

Rastgele başlangıç checkpoint'i **eğitilmemiştir**; anlamlı metin üretmesi beklenmez.

## Eğitim

Kullanım hakkına sahip olduğun UTF-8 metin/kod korpusunu `corpus.txt` olarak hazırla. Boş satırlarla ayrılan paragraflar ayrı belge sayılır. Eğitim ve doğrulama belgeleri ayrılır; tam kopyalar çıkarılır. Etiketsiz belgeler varsayılan olarak Türkçe metin kabul edilir.

```powershell
.\build\Release\tinyllm.exe --train .\corpus.txt --output .\trained-model.bin `
  --steps 2000 --sequence-length 32 --learning-rate 0.001 --save-every 100
```

Metin/kod etiketlerine örnek:

```text
<|tr|><|text|>Türkçe metin örneği.
<|en|><|text|>English text example.
<|code|><|cpp|>int main() { return 0; }
<|code|><|python|>print("hello")
```

Eğitim, model checkpoint'ine ek olarak eşleşen `.tok` tokenizer ve `.adam` optimizer dosyaları üretir. `--resume-checkpoint` ile bu üçlüden devam edilir. Bu dosyalar yerel kullanım içindir ve `.gitignore` nedeniyle Git'e eklenmez.

## Donanım kullanımı

CPU yolu her zaman kullanılabilir. `--device cpu`, `--device vulkan` veya mevcut backend'ler arasından otomatik seçim için `--device auto` kullan. Vulkan backend'i dense ileri geçiş hesaplarını GPU'ya gönderir; attention, örnekleme ve AdamW şu an CPU'dadır. GPU kullanımı tek başına daha hızlı olacağı anlamına gelmez; özellikle küçük modellerde aktarım maliyetleri etkili olabilir.

## Topluluk bağlantıları

- [GamerPG Forum](https://forum.gamerpg.net/)
- [R10 Dev](https://r10dev.net/)

## Yol haritası

Detaylı aşamalar, kapsam ve sınırlamalar için [PLAN.md](PLAN.md) dosyasına bak.

## Lisans

Bu depoda henüz bir açık kaynak lisansı seçilmemiştir. Depoyu görüntülemek, kodu yeniden kullanma veya dağıtma izni verildiği anlamına gelmez.
