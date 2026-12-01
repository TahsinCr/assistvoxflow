# AssistVoxFlow

[![CI][ci-shield]][ci-url]
[![Sürüm v1.0.0-beta][version-shield]][version-url]
[![Python 3.10+][python-shield]][python-url]
[![Node.js 18+][node-shield]][node-url]
[![PyPI SDK][pypi-shield]][pypi-url]
[![npm SDK][npm-shield]][npm-url]
[![C99 / C++17][native-shield]][api-url]
[![TypeScript tanımları][typescript-shield]][api-url]
[![GPL-3.0-only][license-shield]][license-url]

[English][readme-en] | **Türkçe**

[API rehberi][api-url] · [Derleme ve yayın rehberi][build-url] · [Değişiklik günlüğü][changelog-url] · [Performans ölçümleri][benchmarks-url] · [Fork][fork-url] · [Sorun bildirimi][issues-url]

AssistVoxFlow, konuşma tanıma, konuşma sentezi ve gerçek zamanlı ses işleme için yerel bir çalışma zamanı sunar. C99 API’si, C++17 RAII sarmalayıcısı, tip tanımlı Python ve Node.js SDK’ları, komut satırı aracı ve tarayıcıdan erişilen Workbench içerir. Model dosyaları hazır olduğunda çıkarım yerelde çalışır.

| Kullanım alanı | Bileşenler |
| --- | --- |
| Konuşma tanıma | Whisper ve iki dilli Türkçe/İngilizce Balbal. Toplu ve akış halinde tanıma. |
| Konuşma sentezi | Supertonic 3. Uyarlanabilir metin bölümleme ile toplu ve akış halinde PCM çıktısı. |
| Ses işleme | Silero VAD, GTCRN gürültü azaltma, WebRTC AEC3/AGC2, yüksek geçiren filtre ve yeniden örnekleme. |
| Canlı oturumlar | Çift yönlü ses alma ve oynatma, yapılandırılabilir konuşarak kesme (barge-in) ve konuşma olayları. Çift yönlü çalışma ve barge-in bu beta sürümünde deneyseldir. |

## Beta sürümünü kurma

Beta yayımlandığında platformunuza ait yerel arşivi [GitHub Releases][releases-url] üzerinden indirip açın. Arşivde komut satırı aracı, C/C++ başlıkları, paylaşılan çalışma zamanı ve Node-API eklentisi bulunur. PyPI ve npm paketleri SDK ile model kataloğunu içerir. İlgili SDK’yı kurup arşivdeki çalışma zamanının veya eklentinin yolunu aşağıdaki gibi ayarlayın. Yayından önce betayı kaynak koddan derleyerek deneyebilirsiniz.

| Platform | `ASSISTVOXFLOW_LIB` için çalışma zamanı | `ASSISTVOXFLOW_NODE_ADDON` için eklenti |
| --- | --- | --- |
| Linux x86-64 | `lib/libassistvoxflow.so` | `lib/assistvoxflow/assistvoxflow_node.node` |
| macOS arm64 | `lib/libassistvoxflow.dylib` | `lib/assistvoxflow/assistvoxflow_node.node` |
| Windows x86-64 | `bin/assistvoxflow.dll` | `bin/assistvoxflow_node.node` |

```sh
python -m pip install --pre assistvoxflow
npm install assistvoxflow@beta
assistvoxflow --version
```

Komut satırı aracını arşivin `bin` dizininden çalıştırın veya bu dizini `PATH` değişkeninize ekleyin. Kaynak koddan derleme ve platform bağımlılıkları [derleme rehberinde][build-url] yer alıyor.

Uygulamanızı çalıştırmadan önce SDK ortam değişkenlerini ayarlayın. Linux’ta arşiv `/path/to/assistvoxflow` dizinine açıldıysa yollar şu şekilde olur.

```sh
export ASSISTVOXFLOW_LIB=/path/to/assistvoxflow/lib/libassistvoxflow.so
export ASSISTVOXFLOW_NODE_ADDON=/path/to/assistvoxflow/lib/assistvoxflow/assistvoxflow_node.node
```

macOS ve Windows için tablodaki yolları kullanın. PowerShell’de değişkenleri `$env:ASSISTVOXFLOW_LIB` ve `$env:ASSISTVOXFLOW_NODE_ADDON` ile ayarlayın.

## Yerelde derleme ve çalıştırma

Bir C/C++ araç zinciri, CMake 3.20 veya daha yeni bir sürüm ve derleme rehberinde platformunuz için listelenen bağımlılıkları kurun. CPU ön ayarı paylaşılan çalışma zamanını ve komut satırı aracını derler. Node.js eklentisi için N-API başlıkları da gerekir.

```sh
cmake --preset release-cpu
cmake --build --preset release-cpu --parallel
ctest --preset release-cpu
./build-cpu/assistvoxflow info
```

Yerel test için bir model seti indirin veya desteklenen kendi model dosyalarınızın yollarını verin.

```sh
python tools/models/download.py --profile quick
./build-cpu/assistvoxflow stt -m data/models/ggml-small-q5_1.bin -i speech.wav --lang en
```

Model indirme aracı ve SDK’nın ilk kullanımda model dosyalarını bulma işlemi ağa erişebilir. Çevrimdışı çalışmak için yerel model yollarını verin veya indirmeyi kapatarak önbellekteki modelleri kullanın. [Model kataloğunda][models-url] biçimler, niceleme seçenekleri, sağlama toplamları ve ağırlık dosyalarının adresleri bulunur. Model ağırlıkları kendi lisanslarına tabidir.

## Python

Kurulu Python SDK sürümünü `assistvoxflow.__version__` ile okuyabilirsiniz. Linux’ta kaynak kodu CPU ön ayarıyla derledikten sonra SDK’yı aşağıdaki gibi kurun.

```sh
python -m pip install .
export ASSISTVOXFLOW_LIB="$PWD/build-cpu/libassistvoxflow.so"
```

```python
from assistvoxflow import STT, BalbalOptions

with STT("data/models/balbal-v2-manas-q8_0.gguf", language="tr", balbal=BalbalOptions()) as stt:
    print(stt.transcribe("speech.wav").text)
```

## Node.js ve TypeScript

Node.js SDK’sı ESM giriş noktaları, TypeScript tip tanımları ve `version` dışa aktarımı sunar. Linux’ta N-API eklentisini çalışma zamanıyla birlikte derledikten sonra SDK paketini oluşturun.

```sh
cmake --preset release-cpu -DAVF_ENABLE_NODE_BINDING=ON
cmake --build --preset release-cpu --parallel
npm pack
```

Uygulama dizininizde paketi `npm install /path/to/assistvoxflow-1.0.0-beta.tgz` ile kurun. `ASSISTVOXFLOW_NODE_ADDON` değişkenine `build-cpu/bindings/node/assistvoxflow_node.node` dosyasının mutlak yolunu verin.

```ts
import { STT } from 'assistvoxflow/stt';

const stt = await STT.create({ model: 'data/models/balbal-v2-manas-q8_0.gguf', language: 'en' });
try {
  console.log(stt.transcribe('speech.wav').text);
} finally {
  stt.close();
}
```

## C ve C++

C için `<assistvoxflow/assistvoxflow.h>`, C++ için `<assistvoxflow/assistvoxflow.hpp>` başlığını kullanın. Uygulamanızı kurulu `avf::assistvoxflow` CMake hedefine bağlayın. Yüklenen çalışma zamanının sürümünü C’de `avf_version()`, C++’ta `avf::version()` ile öğrenebilirsiniz.

```cpp
#include <assistvoxflow/assistvoxflow.hpp>
#include <iostream>

int main() {
    avf::STT stt("data/models/balbal-v2-manas-q8_0.gguf", "tr");
    std::cout << stt.transcribe_file("speech.wav").text << '\n';
}
```

## Workbench

`make workbench` model yönetimi, canlı konuşma tanıma ve sentez, ses işleme, kaynak kullanımı ve performans ölçümleri için yerel tarayıcı arayüzünü başlatır. Yerel Node eklentisi ile Workbench sunucusunun ve web uygulamasının bağımlılıkları gerekir. Kurulum ve doğrulama adımları [derleme rehberinde][build-url] bulunur.

## Lisans

AssistVoxFlow [GPL-3.0-only][license-url] lisansıyla dağıtılır. Bileşenlere ilişkin atıflar için [NOTICE][notice-url] ve [üçüncü taraf lisanslarına][third-party-url] bakın. Proje politikaları [katkı rehberinde][contributing-url] ve [güvenlik politikasında][security-url] yer alır.

[ci-shield]: https://img.shields.io/github/actions/workflow/status/TahsinCr/assistvoxflow/ci.yml?branch=main&style=for-the-badge&label=CI
[ci-url]: https://github.com/TahsinCr/assistvoxflow/actions/workflows/ci.yml?query=branch%3Amain
[version-shield]: https://img.shields.io/badge/version-v1.0.0--beta-b7a3e3.svg?style=for-the-badge
[version-url]: https://github.com/TahsinCr/assistvoxflow/releases/tag/v1.0.0-beta
[python-shield]: https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/downloads/
[node-shield]: https://img.shields.io/badge/Node.js-18%2B-339933.svg?style=for-the-badge&logo=node.js&logoColor=white
[node-url]: https://nodejs.org/en/download
[pypi-shield]: https://img.shields.io/badge/PyPI-SDK-3775A9.svg?style=for-the-badge&logo=pypi&logoColor=white
[pypi-url]: https://pypi.org/project/assistvoxflow/
[npm-shield]: https://img.shields.io/badge/npm-SDK-CB3837.svg?style=for-the-badge&logo=npm&logoColor=white
[npm-url]: https://www.npmjs.com/package/assistvoxflow
[native-shield]: https://img.shields.io/badge/Native-C99%20%2F%20C%2B%2B17-00599C.svg?style=for-the-badge&logo=cplusplus&logoColor=white
[typescript-shield]: https://img.shields.io/badge/Types-TypeScript-3178C6.svg?style=for-the-badge&logo=typescript&logoColor=white
[license-shield]: https://img.shields.io/badge/license-GPL--3.0--only-blue.svg?style=for-the-badge
[license-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/LICENSE
[readme-en]: https://github.com/TahsinCr/assistvoxflow/blob/main/README.md
[api-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/docs/API.md
[build-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/docs/BUILDING.md
[changelog-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/CHANGELOG.md
[benchmarks-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/benchmarks/README.md
[fork-url]: https://github.com/TahsinCr/assistvoxflow/fork
[issues-url]: https://github.com/TahsinCr/assistvoxflow/issues
[releases-url]: https://github.com/TahsinCr/assistvoxflow/releases
[models-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/manifests/models.catalog.json
[notice-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/NOTICE
[third-party-url]: https://github.com/TahsinCr/assistvoxflow/tree/main/manifests/licenses
[contributing-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/CONTRIBUTING.md
[security-url]: https://github.com/TahsinCr/assistvoxflow/blob/main/SECURITY.md
