# Sıfırdan Küçük Bir Transformer Dil Modeli

## Proje planı

**Durum:** C++ motoru, eğitim hattı, BPE tokenizer ve dil/kod etiketleri hazır; gerçek korpus ve değerlendirme bekliyor
**Amaç:** Eğitim amacıyla, mevcut bir temel modeli veya hazır model ağırlıklarını kullanmadan küçük bir otoregresif Transformer dil modelini C++ ile tasarlamak, eğitmek ve değerlendirmek.

## 1. Hedef ve kapsam

Bu çalışma; tokenizer'dan model mimarisine, rastgele başlatılmış ağırlıklarla eğitimden metin üretimine kadar temel bir dil modeli eğitim hattı oluşturmayı hedefler. Çıktı, sınırlı bir veri kümesinde sonraki token tahmini öğrenen deneysel bir model olacaktır.

Bu proje **GPT/Gemini ölçeğinde genel amaçlı bir asistan üretmeyi hedeflemez**. Modelin sohbet edebilmesi, güvenilir bilgi sunması veya talimatları doğru uygulaması beklenmemelidir. Bunlar, küçük bir temel modelin ötesinde veri, hesaplama, ince ayar ve güvenlik çalışmaları gerektirir.

### İlk sürümün kapsamına dahil olanlar

- Model ağırlıklarının rastgele başlatılması; önceden eğitilmiş ağırlık kullanılmaması.
- Küçük bir decoder-only Transformer mimarisi.
- Projeye ait tokenizer eğitimi ve veri ön işleme hattı.
- İzin ve lisans durumu incelenmiş bir metin veri kümesiyle next-token pretraining.
- C++17 ile derlenen yerel motor; checkpoint yükleme/kaydetme ve metin üretimi.
- Aynı mimari ve checkpoint biçimiyle uyumlu, CPU üzerinde çalışan eğitim hattı.
- Temel nicel değerlendirme, örnek üretimler ve tekrarlanabilir çalıştırma yönergeleri.

### İlk sürümün kapsamı dışında olanlar

- Büyük ölçekli dağıtık eğitim veya GPT/Gemini düzeyinde model geliştirme.
- Chat/instruction tuning, RLHF, araç kullanımı veya üretim asistanı iddiası.
- Web'den izinsiz veri toplama, lisansı belirsiz korpusları kullanma.
- Üretim ortamı API'si, kullanıcı arayüzü, çok kullanıcılı servis ve model barındırma.

## 2. Başarı ölçütleri

İlk sürüm aşağıdaki koşulları sağlamalıdır:

1. Eğitim hattı, temiz bir ortamda belgelenmiş komutlarla başlatılabilmelidir.
2. Aynı yapılandırma, seed ve veri sürümüyle eğitim tekrarlanabilir olmalıdır; donanım ve kütüphane farklarından doğan küçük sayısal sapmalar belgelenmelidir.
3. Eğitim ve doğrulama verisi belge düzeyinde ayrılmalı; doğrulama örnekleri eğitimde kullanılmamalıdır.
4. Eğitim kaybı ve doğrulama kaybı kaydedilmeli, en az bir basit karşılaştırma taban çizgisi raporlanmalıdır.
5. Checkpoint'ten yeniden yükleme ve önceden görülmemiş bir prompt'tan metin üretme çalışmalıdır.
6. Kullanılan veri kaynaklarının lisansları, atıfları, işleme adımları ve bilinen sınırlamaları kaydedilmelidir.
7. Modelin sınırlı kabiliyeti, olgusal güvenilirlik garantisi vermediği ve eğitim verisini ezberleyebileceği açıkça belirtilmelidir.

## 3. Teknik yaklaşım

### Model

- **Mimari:** Decoder-only Transformer; causal self-attention, feed-forward blokları, residual bağlantılar ve layer normalization.
- **Başlangıç ölçeği:** Yaklaşık 5–20 milyon parametre hedefleyen küçük bir yapılandırma. Kesin katman, gizli boyut ve attention head sayısı ilk uygulama ve donanım ölçümünden sonra sabitlenecek.
- **Bağlam uzunluğu:** İlk deneylerde 128–512 token aralığı; bellek ve eğitim kararlılığına göre seçilecek.
- **Amaç fonksiyonu:** Kaydırılmış token dizileri üzerinde çapraz entropi ile sonraki token tahmini.
- **Başlatma ve optimizasyon:** Rastgele ağırlık başlatma; global gradient clipping ile AdamW ve öğrenme oranı azaltımı. Hiperparametreler komut satırında veya yapılandırmada tutulacak.

Bu değerler başlangıç hedefidir, performans garantisi değildir. Model boyutu ve bağlam uzunluğu gerçek donanımda yapılan küçük bir bellek/throughput denemesine göre ayarlanacaktır.

### Tokenizer ve veri hattı

- Byte-level BPE tokenizer, UTF-8 girdiyi kayıpsız byte fallback ile işler; özel tokenlar Türkçe/İngilizce metni ve C++/Python kodunu etiketler. Hedef sözlük yalnızca eğitim belgelerinden öğrenilir ve yan dosyada saklanır.
- Tokenizer yalnızca eğitim bölümü üzerinde eğitilecek; özel tokenlar, bilinmeyen/boş metin davranışı ve kodlama kuralları test edilecek.
- Kaynak metinler normalize edilecek; bozuk, boş ve yinelenen içerik ele alınacak.
- Eğitim/doğrulama ayrımı boş satırlarla ayrılan belge/paragraf bazında yapılacak; tam kopyalar bölmeden önce çıkarılacak. Yakın kopya tespiti ilk sürümde kapsam dışıdır.
- Veri manifestinde kaynak, sürüm/tarih, lisans, indirme veya hazırlama yöntemi, filtreleme ve örnek sayıları tutulacak.
- Lisans ve kullanım koşulları doğrulanamayan veri, ilk sürüm korpusuna alınmayacak.

### Eğitim ve üretim

- Yapılandırma dosyasıyla veri yolu, model boyutu, batch, seed, adım sayısı, optimizasyon ve checkpoint sıklığı belirlenebilecek.
- Eğitim; periyodik metrik, doğrulama, checkpoint ve kesintiden sonra devam ettirme akışını destekleyecek.
- Üretim tarafında sıcaklık, top-k/top-p gibi örnekleme seçenekleri kontrollü biçimde sunulacak; varsayılanlar ve token sınırı belgelenecek.
- CPU yolu her zaman kullanılabilir kalacak; veri okuma, BPE, örnekleme ve CPU fallback çok çekirdekten yararlanabilecek.
- NVIDIA CUDA yolu etkin olduğunda Transformer'ın büyük matris/attention hesapları ve geri yayılım GPU'da çalışacak; model ve aktivasyonlar VRAM'de tutulacak.
- Vulkan yolunda dense forward compute shader hesaplaması uygulandı; attention, örnekleme ve AdamW prototip aşamasında CPU'da çalışır.
- RAM korpus ve CPU tarafı batch/prefetch belleğidir; disk korpus ve checkpoint saklar. CPU ve GPU işleri açıkça bölüştürülür, her ikisinin de yüzde 100 kullanılması hedeflenmez.
- CUDA yoksa veya VRAM yetersizse motor anlaşılır uyarıyla CPU yolunda devam eder; GPU ile CPU arasında her tensörü bölmek yerine aktarım maliyetleri ölçülür.

### Donanım kullanımı ve kabul ölçütleri

- Mevcut geliştirme bilgisayarında Ryzen 5 3600X, 32 GiB sistem RAM'i ve 12 GiB VRAM'li NVIDIA GeForce RTX 3060 algılandı; CUDA Toolkit/`nvcc` kurulu.
- Vulkan runtime/SDK algılanır durumda. Vulkan cihaz algılama aktifleştirildi; hesaplama shader katmanı henüz eklenmedi.
- CUDA MSBuild entegrasyonu bu ortamda yapılandırma aşamasında başarısız oldu. CUDA gerektirmeyen derleme CPU/OpenMP ile çalışmayı sürdürür.
- CPU thread sayısı, batch boyutu ve VRAM/RAM üst sınırları kullanıcı tarafından ayarlanabilmeli; makineyi kilitlememek için varsayılanlar ölçülü olmalıdır.
- Aynı yapılandırma ve batch ile CPU/GPU loss sonuçları tolerans içinde karşılaştırılır; eğitim throughput'u ve tepe RAM/VRAM kullanımı raporlanır.
- GPU hızlandırması varsayılmadan önce gerçek donanımda benchmark yapılır. Küçük modelde GPU aktarım maliyeti nedeniyle CPU'nun daha hızlı olabileceği kabul edilir.

## 4. Aşamalar ve teslimatlar

| Aşama | Çalışma | Teslimat / tamamlanma koşulu |
|---|---|---|
| 0. Ortam ve gereksinimler | C++17 derleyicisi, CMake ve kullanılabilir CPU/GPU belleğini doğrula; küçük bir derleme ve çalışma denemesi yap. | Tekrarlanabilir yerel derleme ortamı ve ölçülmüş bellek/performans notu. |
| 1. Veri ve tokenizer | İzinli, küçük bir korpus seç; lisansı kaydet; temizleme, belge bazlı bölme ve tokenizer eğitimini uygula. | Sürüm kontrollü veri manifesti, tokenizer ve veri hattı kontrolleri. |
| 2. Model ve testler | C++ Transformer bloklarını, causal maskeyi, checkpoint biçimini ve ağırlık sayımını uygula; şekil, checkpoint ve nedensellik testleri ekle. | Testleri geçen yerel inference motoru ve doğrulanmış checkpoint yükleme/kaydetme. |
| 3. Eğitim hattı | Byte pencereleri, geri yayılım, AdamW, doğrulama kaybı, loglama, seed ve ağırlık checkpoint'lerini birleştir. | Küçük ölçekte kaybı düşüren eğitim adımı ve checkpoint'ten ağırlıklarla devam ettirme denemesi. |
| 4. Değerlendirme ve üretim | Test bölümünde kayıp/perplexity ölç; taban çizgisi ve örnek üretimleri kaydet; ezberleme ve kalite sınırlamalarını incele. | Değerlendirme raporu ve checkpoint yükleyerek çalışan metin üretimi. |
| 5. Paketleme ve dokümantasyon | Kurulum, veri hazırlama, eğitim, devam ettirme ve üretim adımlarını açıkla; bilinen sorunları listele. | Başka bir geliştiricinin yönergelerle deneyi yeniden çalıştırabilmesi. |

Her aşama, sonraki aşamaya geçmeden önce temel doğrulama ve tamamlanma ölçütlerini karşılamalıdır. İlk çalışan uçtan uca sürüm elde edilince kapsam genişletme ayrıca kararlaştırılmalıdır.

## 5. Değerlendirme yöntemi

- Eğitim ve doğrulama kaybı eğitim boyunca izlenecek; test bölümü yalnızca son değerlendirme için kullanılacak.
- Perplexity raporlanırsa tokenizasyon ve değerlendirme yöntemiyle birlikte verilecek; farklı tokenizer kullanan modellerle doğrudan karşılaştırma yapılmayacak.
- En az bir basit taban çizgisi (ör. unigram veya küçük n-gram) kullanılacak.
- Sabit, eğitim dışı prompt'lar ile örnekler üretilecek; Türkçe akıcılık, tekrar, bozuk çıktı ve istenmeyen ezberlenmiş içerik gözlemsel olarak not edilecek.
- Küçük korpus ve küçük model sonuçlarının genellenebilir olmadığı açıkça belirtilecek.

## 6. Riskler ve azaltımlar

| Risk | Azaltım |
|---|---|
| Yetersiz veri veya lisans belirsizliği | Küçük ve izin durumu belgelenmiş kaynaklarla başla; kaynak manifesti ve atıf tut. |
| Bellek yetersizliği ya da uzun eğitim süresi | Önce küçük bir deneme yap; dizi/batch/model boyutunu ölçüme göre düşür; checkpoint ve devam ettirmeyi kullan. |
| Modelin anlamlı metin üretememesi | Beklentiyi next-token öğrenimiyle sınırla; veri, tokenizasyon ve kayıp eğrilerini ayrı ayrı incele. |
| Eğitim verisini ezberleme veya tekrar | Yinelenenleri azalt; ayrık test verisi kullan; örnek çıktıları ve bilinen sınırlamaları kontrol et. |
| Değerlendirme sızıntısı veya yanıltıcı kıyas | Belge bazlı ayırma yap; tokenizer'ı yalnızca eğitim verisinde eğit; yöntemi raporla. |
| Ortamlar arasında farklı sonuçlar | Bağımlılıkları ve seed'i sabitle; donanım, sürüm ve yapılandırmayı kaydet; bit düzeyinde aynı sonucu garanti etme. |

## 7. Çalışma ilkeleri ve sürümleme

- Kod, yapılandırma ve dokümantasyon sürüm kontrollü tutulmalı; büyük veri dosyaları ve checkpoint'ler depoya eklenmemelidir.
- Deney yapılandırmaları, veri sürümü/hash'i, kod revizyonu, ortam sürümleri ve seed ile ilişkilendirilmelidir.
- Checkpoint'ler açıkça belirlenmiş yerel bir çıktı dizinine yazılmalı; disk alanı ve yeniden başlatma davranışı belgelenmelidir.
- Hatalar görünür olmalı; bozuk veri, eksik checkpoint veya uyumsuz yapılandırma sessizce geçilmemelidir.
- Lisans, gizlilik ve veri kaynağı kısıtları koddan bağımsız olarak da dokümante edilmelidir.

## 8. İlk uygulama öncesi netleştirilecekler

Uygulamaya geçmeden önce şu noktalar ortam ve veri seçeneklerine göre doğrulanmalıdır:

- Kullanılabilir donanım ve eğitim için ayrılabilecek süre.
- Eğitim metinlerinin kaynağı ve lisansının kullanım amacına uygunluğu.
- C++ derleyicisi, CMake sürümü ve hedeflenen Windows yapılandırması.
- İlk hedef dilin Türkçe olup olmadığı ve korpusun bunu temsil edip etmediği.

Bu kararlar, modelin temel kapsamını değiştirmek yerine ilk yapılandırmanın ve eğitim hedefinin gerçekçi biçimde belirlenmesini sağlar.

## 9. Eksikler için genişletilmiş yol haritası

Mevcut çıktı, eğitim motoru prototipidir; eğitilmiş bir model veya proje üreten bir kod asistanı değildir. Aşağıdaki aşamalar bu iki hedefi birbirinden ayırır. Her aşamanın çıkış ölçütü karşılanmadan bir sonrakine geçilmemelidir.

| Sıra | Aşama | Yapılacaklar | Çıkış ölçütü / bağımlılık |
|---|---|---|---|
| 1 | Veri ve tokenizer | BPE tokenizer ve dil/kod etiketleri uygulandı. Sonraki iş, Türkçe/İngilizce metin ile C++/Python kodunu kaynak/lisans bilgisi bulunan ayrı korpuslardan hazırlamak; veri manifesti ve depo bazında yakın kopya azaltma eklemek. | Tokenizer yan dosyası model sözlüğüyle eşleşir; belgeler ve depolar eğitim/doğrulama/test arasında sızmaz. Lisanslı veri kaynakları gereklidir. |
| 2 | Eğitim güvenilirliği ve hızlandırma | AdamW momentleri ve adım sayısı `.adam` sidecar dosyasına kaydedilir; `--resume-checkpoint` ile ağırlık + optimizer birlikte yüklenir. CPU/OpenMP yolu uygulandı; Vulkan dense forward ve cihaz algılama uygulandı. CUDA dense compute backend'i ayrı tamamlanacak. Yapılandırma, veri sürümü/hash'i, kayıp ve kaynak tüketimini kaydet. | CPU fallback, AdamW sidecar ve ağırlık+optimizer resume testleri geçer; CUDA MSBuild ve Vulkan eğitim backbone benchmark'ı yapılır. |
| 3 | Model değerlendirmesi | Ayrı test bölümü, perplexity ve basit taban çizgisi ekle. Türkçe metni ve C++/Python görevlerini ayrı ölç; ezberleme, bozuk çıktı ve bağlam uzunluğu davranışını değerlendir. | Önceden belirlenmiş kalite eşikleri ve sınırlılıklar raporlanır. Sonuç yetersizse model/veri boyutu ve donanım bütçesi tekrar planlanır. |
| 4 | Talimat ve kod eğitimi | Temel model değerlendirmesi yeterliyse lisansı uygun, insan tarafından gözden geçirilmiş talimat örnekleri hazırla. Tek dosya görevlerinden başlayıp çok dosyalı C++/Python proje görevlerine ilerle; açık dil ve dosya etiketleri kullan. | Model, görülmemiş küçük görevlerde istenen dosya biçimini izler; derleme/test sonuçları ve hata oranı raporlanır. Küçük eğitim modelinin kod asistanı kalitesi garanti edilmez. |
| 5 | Proje-asistanı uygulama katmanı | İstekleri yapılandırılmış proje planı ve dosya değişikliklerine dönüştüren bir uygulama kur. C++ motoruyla açık bir yerel arayüz üzerinden konuş; değişiklikleri önce diff/önizleme olarak göster, kullanıcı onayıyla uygula, derleme/test çıktısını geri besle. | Çok dosyalı örnek projede dosyalar doğru yerlere yazılır; başarısız derleme görünür olur; kullanıcı onayı olmadan proje değişikliği yapılmaz. |
| 6 | Paketleme ve ürünleştirme | EXE dağıtımını, model dosyası seçimini, kurulum/doğrulama yönergelerini ve gerekiyorsa basit arayüzü hazırla. Model ağırlıklarını uygulama ikilisinden ayrı tut; donanım ve depolama gereksinimlerini açıkla. | Temiz bir Windows ortamında kurulum, model yükleme, örnek üretim ve proje akışı belgelenmiş şekilde çalışır. |

### Yol haritası karar kapıları

- Şu an gerçek eğitim verisi veya eğitilmiş checkpoint bulunmuyor; 1. aşama için kullanıcı tarafından seçilmiş, kullanım hakkı doğrulanmış kaynaklar gerekiyor.
- İlk hedef kapsam, mevcut konuşmaya göre Türkçe/İngilizce metin ile C++/Python kodudur; veri oranları ve proje görevleri değerlendirme sonuçlarına göre ayarlanacaktır.
- 5–20 milyon parametreli mevcut öğrenme modeli, profesyonel kod asistanı için yeterli kabul edilmemelidir. 3. aşamadan sonra kalite hedefleri karşılanmıyorsa daha büyük model ve GPU/bütçe ihtiyacı ayrıca kararlaştırılmalıdır.
- Bu yol haritası GPT/Gemini ölçeğinde temel model geliştirme veya doğruluk garantisi vaat etmez; önce ölçülebilir, yerel ve sınırlı bir prototip hedeflenir.
