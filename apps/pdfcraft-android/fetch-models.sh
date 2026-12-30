#!/usr/bin/env bash
# Fetches the text-recognition models (Recognize text) into assets/models/, checked by SHA-256,
# with their licence and an attribution note: what `cargo xtask models` does in the full PdfCraft
# workspace. The public repository (artcraft-android/pdfcraft-android) commits them, so its builds
# (F-Droid's too) download nothing; this fetches them again. Without them the app still builds, and
# Recognize text says it isn't installed.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
out="$root/assets/models"
mkdir -p "$out"

licence_url="https://www.apache.org/licenses/LICENSE-2.0.txt"
licence_sha="cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
author="PaddlePaddle Authors (PaddleOCR)"

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fetch URL FILE SHA256: download unless the file is already there with the right hash
fetch() {
  local url="$1" file="$2" want="$3"
  if [ -f "$file" ] && [ "$(sha256 "$file")" = "$want" ]; then return; fi
  curl -fsSL --retry 3 -o "$file.part" "$url"
  local got
  got="$(sha256 "$file.part")"
  if [ "$got" != "$want" ]; then
    rm -f "$file.part"
    echo "error: $url has SHA-256 $got, expected $want" >&2
    exit 1
  fi
  mv "$file.part" "$file"
}

fetch "$licence_url" "$out/ppocrv6-small.LICENCE.txt" "$licence_sha"

# PP-OCRv6 small (Latin): detection and recognition, pinned to their Hugging Face revisions
fetch "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.onnx" \
  "$out/ppocrv6-small-det.onnx" "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"
fetch "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.onnx" \
  "$out/ppocrv6-small-rec.onnx" "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634"

# The Persian models (ketab_v10.onnx, fas.traineddata) and the rest of ATTRIBUTION.txt are committed
# in assets/models and not fetched here; the Latin entries are rewritten.
{
  echo "PdfCraft's text recognition (Scan & OCR) uses these models, unmodified."
  for entry in \
    "ppocrv6-small-det.onnx|PaddleOCR PP-OCRv6 small text detection model|https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx" \
    "ppocrv6-small-rec.onnx|PaddleOCR PP-OCRv6 small text recognition model|https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx"; do
    IFS='|' read -r file title source <<<"$entry"
    echo
    echo "$file"
    echo "  $title"
    echo "  by $author"
    echo "  from $source"
    echo "  licence: Apache-2.0 (full text in ppocrv6-small.LICENCE.txt)"
  done
  # the Persian entries, kept from the committed file
  [ -f "$out/ATTRIBUTION.txt" ] && echo && sed -n '/^fas.traineddata$/,$p' "$out/ATTRIBUTION.txt"
} >"$out/ATTRIBUTION.txt.part"
mv "$out/ATTRIBUTION.txt.part" "$out/ATTRIBUTION.txt"
echo "models in $out"
