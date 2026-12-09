# 测试用的音频

全部是用 ffmpeg 合成的 440 Hz 正弦波（1.5 秒、单声道），不含任何真实录音，可以进仓库。`tests/test_media_audio.py` 用它们测格式识别、读时长与下载后的处理。

生成命令（在本目录里执行，`ff` 是 `ffmpeg -hide_banner -loglevel error -y -bitexact` 的简写，`S` 是 `sine=frequency=440:sample_rate=8000:duration=1.5`）：

| 文件 | 内容 | 命令 |
| --- | --- | --- |
| `plain.mp3` | MP3（MPEG 2.5 Layer III，8 kbps CBR），不带 ID3 与 Xing 头，以帧头开头 | `ff -f lavfi -i "$S" -ac 1 -c:a libmp3lame -b:a 8k -id3v2_version 0 -write_xing 0 plain.mp3` |
| `tagged.mp3` | MP3，以 ID3v2.4 标签开头（标题 `sine`），带 Xing 头 | `ff -f lavfi -i "$S" -ac 1 -c:a libmp3lame -b:a 8k -id3v2_version 4 -metadata title=sine tagged.mp3` |
| `sine.m4a` | M4A（AAC），主品牌 `M4A ` | `ff -f lavfi -i "$S" -ac 1 -c:a aac -b:a 16k sine.m4a` |
| `generic.mp4` | 同样的 AAC，装在主品牌是通用的 `isom` 的 MP4 里 | `ff -f lavfi -i "$S" -ac 1 -c:a aac -b:a 16k -f mp4 -brand isom generic.mp4` |
| `sine.flac` | FLAC | `ff -f lavfi -i "$S" -ac 1 -c:a flac sine.flac` |
| `vorbis.ogg` | Ogg Vorbis | `ff -f lavfi -i "$S" -ac 1 -c:a libvorbis -q:a 0 vorbis.ogg` |
| `opus.ogg` | Ogg Opus（48 kHz） | `ff -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=1.5" -ac 1 -c:a libopus -b:a 8k opus.ogg` |
| `flac_in.ogg` | 装在 Ogg 里的 FLAC（反例，不支持） | `ff -f lavfi -i "$S" -ac 1 -c:a flac -f ogg flac_in.ogg` |
| `sine.wav` | WAV（16 位 PCM） | `ff -f lavfi -i "$S" -ac 1 -c:a pcm_s16le sine.wav` |
| `adts.aac` | ADTS 封装的 AAC（反例，不能认成 MP3） | `ff -f lavfi -i "$S" -ac 1 -c:a aac -b:a 16k -f adts adts.aac` |

生成时用的是 ffmpeg 9.1（Homebrew 的 ffmpeg-full，2026-12-08）。MP3 读出的时长比 1.5 秒略长（编码器的延迟与补齐），测试里的容差考虑了这一点。
