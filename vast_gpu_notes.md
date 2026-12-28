# Nhật Ký Thuê GPU Vast.ai (Blacklist & Whitelist)

> Cập nhật tự động theo thực tế chạy dự án `MT-Video`. `scripts/vast_guard.py find-gpu` tự động đọc file này để loại bỏ toàn bộ `Offer ID` trong Danh Sách Đen và ưu tiên Danh Sách Ưu Tiên (trong trần giá `dph <= 0.20`).

## 1. Danh Sách Ưu Tiên (Whitelist — Chạy Ngon, Mạng Nhanh, Ổn Định)
| Offer ID | GPU | Cấu hình ghi nhận | Direct IP / Ghi chú |
| --- | --- | --- | --- |
| `67088761` | RTX 4080 `[2x NVENC]` (Japan, JP) | Core i7-8700K 12 vCPU, 16 GB VRAM, `CUDA 13.2`, `dlperf=53.2`, `882M/808M`, `rel=0.971`, `$0.173/h` base (`$0.19/h` total) | `218.112.61.47` (`machine_id=159389`, `host_id=675069`) — **ƯU TIÊN SỐ 1 (người dùng ghim)**: gần VN, `2x NVENC`, giá cực tốt dưới trần `$0.20/h`. |
| `63653245` | RTX 4060 Ti | 22 vCPU, 32.1 GB RAM, 16.4 GB VRAM | `115.76.107.86` — SSH mượt, NVENC/Zero-Copy ổn định (`<= $0.20/h`). |
| `63773926` | RTX 4060 Ti | 12 vCPU, 64.3 GB RAM, 16.4 GB VRAM | `83.37.20.183` — Render full 27,170 frame ổn định không rớt (`<= $0.20/h`). |
| `64166538` | RTX 4070S Ti (Quebec, CA) | Ryzen 9 5950X 32 vCPU, 16 GB VRAM, `dlperf=51.1`, `1744M/2292M`, `rel=0.984` | `142.184.170.168` (`machine_id=158534`, `host_id=546829`) — SSH trực tiếp mượt, Drive->GPU nhanh, NVDEC/NVENC + RoFormer `4.16 it/s` (`100%` GPU, `61°C`) cực kỳ ổn định (`$0.195/h` base). |
| `64692967` | RTX 4060 Ti (Vietnam, VN) | `dlperf=22.5`, `899M/688M`, `$0.120/h` | `27.65.213.116` — Gần VN, `hevc_nvenc` `313 fps`, RoFormer + RapidOCR CUDA chạy mượt không lỗi (`$0.120/h`). |
| `64338297` | RTX 4060 Ti (Japan, JP) | Ryzen 7 5700X 16 vCPU, 16 GB VRAM, `dlperf=22.5`, `1737M/1779M`, `rel=0.965` | `111.104.43.22` (`machine_id=159721`, `host_id=707637`) — Gần VN, mạng rất nhanh (`1.7 Gbps`), `hevc_nvenc` `250–309 fps`, RoFormer `1.82 it/s` (`100%` GPU) ổn định không lỗi (`$0.121/h` base). |
| `64639270` | RTX 4070S Ti (Vietnam, VN) | 28 vCPU Xeon E5-2680 v4, 32 GB RAM, 16 GB VRAM, `CUDA 13.2`, `$0.168/h` | `14.226.231.202` (`host_id=635627`) — `PyNvVideoCodec 3.0.0` đạt **`164.5 fps` (`5.48x`)**, `Drive -> GPU` và `SCP -> máy nhà` cực nhanh (`23–29 MB/s`), nhưng `rclone GPU -> Drive` bị bóp còn `~195 KB/s` (cần kéo qua `SCP` rồi đẩy từ máy nhà). |
| `65359121` | RTX 4070 (Indiana, US) | 12 GB VRAM, `rel=0.988`, `$0.0952/h` | `99.22.20.240` — SSH & NVENC Zero-Copy `263.6 fps` (`8.79x`) chạy mượt từ Prep đến Step 5 không lỗi. |
| `64498982` | RTX 4070S Ti (Colorado, US) | 16 GB VRAM, `CUDA 13.5`, `dlperf=50.8`, `915M/921M`, `$0.175/h` | `204.57.25.221` (`host_id=342036`, `mach_id=141787`) — SSH trực tiếp 69s, `hevc_nvenc` 3 luồng `~1,680 fps`, `BandIt v2` + `PyNvVideoCodec 3.0.0` (`724 fps`) + `PP-OCRv5 SERVER CUDA` (`88 câu/s`) + `GPU->Drive` `~50+ MB/s` cực mượt. |
| `66019197` | RTX 4080 (Japan, JP) | 12 vCPU, 32 GB RAM, 16 GB VRAM, `CUDA 13.2`, `dlperf=53.2`, `808M/882M`, `$0.175/h` | `218.112.61.47` (`host_id=675069`, `mach_id=159389`) — Gần VN, mạng nhanh (`808/882 Mbps`), `VieNeu-TTS v3` + 4 worker Zero-Copy `hevc_nvenc` hoàn tất phim 2h11m trong `1041.8s` + `GPU->Drive` cực mượt. |
| `66563333` | RTX 4070S Ti `[2x NVENC]` (Norway, NO) | 16 GB VRAM, `CUDA 13.2`, `dlperf=51.1`, `910M/924M`, `rel=0.952`, `$0.1485/h` | `81.0.168.20` (`ssh4.vast.ai:31892`, instance `67105586`) — Rẻ & rất nhanh: `VieNeu-TTS v3` (2.943 câu) + 4 worker Zero-Copy `hevc_nvenc` hoàn tất phim `2h04m45s` trong `972.9s` + `GPU->Drive` mượt mà (~`$0.064`/phiên). |
| `61791024` | RTX 4070 Ti `[2x NVENC]` (Vietnam, VN) | 12 GB VRAM, `CUDA 13.2`, `dlperf=34.5`, `426M/418M`, `rel=0.995`, `$0.133/h` | `27.72.104.163` (`ssh8.vast.ai:30832`, instance `67469856`) — Gần VN, siêu rẻ & mượt: `VieNeu-TTS v3` (4.894 câu `71.9s`) + 4 worker Zero-Copy `hevc_nvenc` hoàn tất phim `2h28m` (`266,574` frames) trong `1070.6s` (`312.7 fps`!) + `GPU->Drive` ~2 phút (~`$0.060`/phiên). |
| `61182319` | RTX 4090 (US) *(Tham khảo — vượt trần `$0.20/h`)* | California US, `$0.430/h`, `7299M/5634M`, `rel=0.997` | Proxy `ssh1.vast.ai` ổn định, `hevc_nvenc` + Zero-Copy `319–327 fps`. Không thuê mặc định do vượt trần `$0.20/h` và cước mạng `$0.012/GB`. |

## 2. Danh Sách Đen (Blacklist — Lỗi, Cấm Thuê Lại)
| Offer ID | GPU | Lỗi gặp phải |
| --- | --- | --- |
| `47959572` | RTX 4080 Super | Host khóa `NVENC/NVDEC` (`nvEncOpenEncodeSessionEx returned error 2` & `CUDA_ERROR_NO_DEVICE` trên ffmpeg hwaccel), đồng thời thiếu CUDA cuDNN cho OCR. |
| `61062517` | RTX 4070S Ti | Tự `exited` ngay khi đang cài môi trường (instance `63856752`). |
| `62625634` | RTX 4060 Ti | Lỗi `banner exchange: Connection to UNKNOWN port -1: Connection refused` (từ chối SSH cả proxy lẫn IP trực tiếp, instance `63858412`). |
| `62538222` | RTX 4090 (DK) | Host lỗi `hevc_nvenc: OpenEncodeSessionEx failed: unsupported device (2)` và direct IP timeout (`62.107.25.205:30321`), instance `64003357`. |
| `64381648` | RTX 4070S Ti (CA) | Host không mount `libnvidia-encode.so.1` dù đã truyền `NVIDIA_DRIVER_CAPABILITIES=all`, instance `64447139`. |
| `61678066` | RTX 4080S (TH) | Lỗi `banner exchange: Connection to UNKNOWN port -1: Connection refused` (từ chối SSH cả proxy lẫn IP trực tiếp), instance `64448226`. |
| `62205999` | RTX 4060 Ti (HK) | Lỗi `hevc_nvenc: OpenEncodeSessionEx failed: unsupported device (2)` và direct IP timeout (`61.15.193.68:20231`), instance `64692493`. |
| `56780432` | RTX 4060 Ti (CA) | Lỗi `hevc_nvenc: OpenEncodeSessionEx failed: unsupported device (2)`, instance `64693551`. |
| `62329766` | RTX 4070S (TW) | Rớt SSH giữa chừng & lỗi `curl: (35) SSL unexpected eof while reading` khi setup (instance `65416362`). |
| `55777391` | RTX 4070S (CA, US) | Đóng kết nối SSH ngay khi vừa chạy (`142.252.100.103`, instance `65418247`). |
| `55777386` | RTX 4070S (CA, US) | Cùng host `142.252.100.103` treo không mở cổng SSH (instance `65420478`). |
| `64923171` | RTX 4070S (CN) | Kẹt `loading` quá lâu & nằm tại China (`CN`) bị chặn tải gói cài đặt (instance `65418850`). |
| `62953061` | RTX 4060 Ti (VN) | Lỗi `hevc_nvenc: OpenEncodeSessionEx failed: unsupported device (2)` (`171.240.181.70`, instance `65419337`). |
| `65417162` | RTX 4060 Ti (VN) | Cùng host `171.240.181.70` lỗi `hevc_nvenc: OpenEncodeSessionEx failed: unsupported device (2)` (instance `65419833`). |
| `64932987` | RTX 3060 (PL) | `host_id=115630` (`mach_id=156991`) — lỗi `hevc_nvenc: OpenEncodeSessionEx failed: unsupported device (2)` (instance `65439440`). |
| `61824329` | RTX 5060 Ti (US) | `host_id=154485` (`mach_id=154538`, `148.135.39.231`) — SSH `Connection refused/reset` & proxy port `-1` (instance `65440595`). |
| `65219920` | RTX 3060 (VN) | `host_id=95374` (`mach_id=16245`, `42.112.104.95`) — lỗi `hevc_nvenc: OpenEncodeSessionEx failed: unsupported device (2)` (instance `65441576`). |
| `65585573` | RTX 4070S Ti (Manitoba, CA) | Lỗi `hevc_nvenc: Cannot load libnvidia-encode.so.1` dù đã truyền `NVIDIA_DRIVER_CAPABILITIES=all` (instance `65847134`). |
| `64930190` | RTX 4070S Ti (Vietnam, VN) | Treo `loading` quá 5 phút khi kéo image (instance `65993620`). |
| `66755483` | RTX 4070S Ti (Manitoba, CA) | Không mount `libnvidia-encode.so.1` dù đã truyền `NVIDIA_DRIVER_CAPABILITIES=all` (`host_id=271527`, `mach_id=152100`, instance `66770397`). |
| `64307667` | RTX 4070S Ti (Latvia, LV) | Treo 35 phút khi lấy SSH (`disk=0.0/60.0G`, `cpu=0.2%`, `util=0%`, instance `67101215`, tốn `$0.118`). |
| `49834182` | RTX 4070S Ti (Norway, NO) | Treo `loading` quá 6 phút không vào SSH (instance `67251237`). |
| `48221812` | RTX 4060 Ti (Kentucky, US) | Chuyển `offline` ngay sau khi thuê (instance `67458945`). |
| `58512998` | RTX 4070 (United Kingdom, GB) | Lỗi `h264_nvenc: Cannot load libnvidia-encode.so.1` dù đã truyền `NVIDIA_DRIVER_CAPABILITIES=all` (instance `67874899`, 2026-12-25). |
| `65709532` | RTX 4070 Ti (Quebec, CA) | Rớt SSH giữa chừng khi đang chạy `render_review_video.py` (`76.68.156.125`, `host_id=666352`, instance `68254664`, 2026-12-27). |
| `63749133` | RTX 4060 Ti (Alberta, CA) | Treo `loading` quá 260s không mở SSH (instance `68256474`, 2026-12-27). |
| `63912393` | RTX 4080 laptop (Kazakhstan, KZ) | Rớt SSH giữa chừng khi đang chạy `render_review_video.py` (`85.92.121.239`, instance `68270378`, 2026-12-27). |

| `68287034` | RTX 4070S Ti | Fail NVENC (instance `68474872`): SSH failed: Welcome to vast.ai. If authentication fails, try again after a few seconds, and double check your ssh key. Have fun! [h264_nvenc @ 0x581d16b11100] Cannot load libnvidia (2026-12-28). |

| `62523683` | RTX 4060 Ti | SSH boot timeout/error (prewarm `68486829`): Instance #68486829 hung before SSH ready (480s) (2026-12-28). |

## 3. Lưu Ý Cài Môi Trường OCR (Tránh Rơi Về CPU)
- Khi chạy `step3_ocr_sheet_fast.py` trên image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, luôn cài đủ `onnxruntime-gpu rapidocr-onnxruntime nvidia-cudnn-cu12 nvidia-cublas-cu12` và chạy `ldconfig` cho `nvidia/*/lib` để `RapidOCR` chạy trên GPU CUDA (tránh rơi về CPU).
