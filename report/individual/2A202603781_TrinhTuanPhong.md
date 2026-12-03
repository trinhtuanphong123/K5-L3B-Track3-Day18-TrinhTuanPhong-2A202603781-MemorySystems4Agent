# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Trịnh Tuấn Phong
- **MSSV:** 2A202603781
- **Link repo và commit code đã chạy:** `https://github.com/trinhtuanphong123/K5-L3B-Track3-Day18-TrinhTuanPhong-2A202603781-MemorySystems4Agent` (commit code & log đã chạy: `c9ee6e6`)
- **Môi trường thực tế:** Windows, Python `3.13.13`, `pytest 9.1.1`, `python-dotenv 1.2.3` (offline 100%, không dùng API key hay dịch vụ mạng)
- **Lệnh cài đặt và chạy kiểm chứng từ root repo:**

```powershell
# (Khuyến nghị trên môi trường sạch)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt

# Kiểm tra file khóa và chạy toàn bộ bộ test + benchmark
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

*(Ghi chú môi trường máy cá nhân: trên global Python cài sẵn plugin `arize-phoenix` bị xung đột nội bộ với `fastapi`, nên khi chạy bằng global Python cần đặt `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"` hoặc dùng `.venv` sạch theo lệnh trên.)*

---

## Thiết kế CP1–CP3

### 1. Kiến trúc ba lớp bộ nhớ và phân tách trách nhiệm

Hệ thống tách rõ ba lớp bộ nhớ thay vì gom chung vào một cấu trúc trên RAM:

1. **Short-term / Within-session memory:** Lưu lịch sử tin nhắn trong phạm vi một `thread_id`. Ở `BaselineAgent` (`lab/src/agent_baseline.py`), `SessionState` giữ toàn bộ `messages` trên RAM và gửi lại nguyên văn ở mỗi lượt; sang thread mới, Baseline không mang theo fact cũ và không ghi `User.md`.
2. **Persistent memory (`User.md`):** Lưu các fact ổn định về người dùng trên ổ đĩa thông qua `UserProfileStore` (`lab/src/memory_store.py`). Khi khởi tạo lại `AdvancedAgent` từ cùng `state_dir`, agent đọc lại `User.md` từ đĩa nên vẫn nhớ qua phiên mới và qua lần restart.
3. **Compact memory:** Quản lý bởi `CompactMemoryManager` và `summarize_messages` (`lab/src/memory_store.py`). Khi tổng token của `summary + messages` trong một thread vượt `threshold_tokens` và số tin nhắn lớn hơn `keep_messages`, các tin nhắn cũ hơn phần recent được nén vào `summary`, còn đúng `keep_messages` tin nhắn gần nhất được giữ nguyên văn.

### 2. Token estimator dùng chung (`estimate_tokens`)

- Triển khai tại `lab/src/memory_store.py`: chuẩn hóa khoảng trắng đầu/cuối; trả về `0` nếu chuỗi rỗng hoặc toàn khoảng trắng; ngược lại ước lượng xác định bằng `(len(cleaned) + 3) // 4` (xấp xỉ 4 ký tự/token, luôn trả về `int > 0`).
- Cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager` đều dùng chung một hàm `estimate_tokens()` để phép so sánh hai agent nhất quán.

### 3. Hồ sơ `User.md`, CRUD và bảo vệ đường dẫn (`UserProfileStore`)

- **Định dạng hồ sơ:** Markdown có cấu trúc đọc được bằng mắt thường (`- **<Nhãn tiếng Việt>** (<key>): <giá trị>`) theo 8 field trong `PROFILE_FIELDS` (`name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`).
- **Bảo vệ đường dẫn (`path_for`):** Từ chối ngay bằng `ValueError` mọi `user_id` rỗng, bằng `.` / `..`, hoặc chứa `/`, `\`, `:`, `..`, `\x00`. Các ID đơn giản `[a-z0-9][a-z0-9_-]*` ánh xạ trực tiếp sang `<root_dir>/<user_id>/User.md`; các ID hợp lệ có chữ hoa/Unicode được chuẩn hóa kèm hậu tố SHA-256 10 ký tự để không va chạm trên hệ thống tệp không phân biệt hoa thường (Windows), sau đó kiểm tra cuối bằng `candidate.resolve().is_relative_to(root_dir.resolve())`.
- **CRUD & nhất quán byte:** `read_text` trả chuỗi rỗng khi chưa có file; `write_text` tạo thư mục cha tự động và ghi UTF-8 với `newline="\n"` để `file_size` nhất quán giữa Windows và Linux; `edit_text` thay đúng lần xuất hiện đầu tiên (`replace(..., 1)`) và trả `bool`.

### 4. Trích xuất fact, xử lý correction và lọc nhiễu (`extract_profile_updates`)

- Tận dụng helper có sẵn trong `lab/src/vi_text.py` (`normalize_text`, `split_sentences`, `find_known_locations`).
- **Lọc câu hỏi (`_is_question`):** Bỏ qua câu kết thúc bằng `?` hoặc câu truy vấn/yêu cầu nhắc lại (`ở đâu`, `tên gì`, `nghề gì`, `phải không`, `có sống ở`, `nhắc lại giúp`...) để câu hỏi chứa địa danh cũ không bao giờ ghi đè hồ sơ.
- **Phân tích theo mệnh đề cho correction và nhiễu:** Tách câu theo dấu phẩy/chấm phẩy và liên từ đối lập (`nhưng`, `chứ`, `tuy nhiên`, `dù`, `trong khi`):
  - Với `location` (`_extract_location`): ưu tiên mẫu cập nhật tường minh (`cập nhật/chuyển/đổi từ X sang/về Y`), bỏ qua mệnh đề phủ định/tạm thời (`không còn ở`, `không sống ở`, `chỉ là nơi`, `đi họp`, `bay ra họp`, `công tác`, `lúc đầu`, `trước đó`, `ví dụ cũ`).
  - Với `profession` (`_extract_profession`): bỏ qua mệnh đề câu đùa/phủ định/nghề cũ (`câu đùa`, `đùa rằng`, `không còn làm`, `đừng nói`, `thông tin cũ`), chỉ cập nhật từ mệnh đề khẳng định hoặc chuyển nghề hợp lệ.
  - Khi `upsert_facts` ghi vào `User.md`, các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) được **ghi đè bằng giá trị mới** thay vì nối thêm, đảm bảo câu trả lời recall không liệt kê lẫn cả giá trị cũ và mới. Các trường đa giá trị (`interests`, `response_style`) được gộp loại trùng có giới hạn số mục để giữ độ gọn.

### 5. Compact memory và bảo toàn fact dài hạn (`CompactMemoryManager`, `summarize_messages`)

- Trong `CompactMemoryManager.append`: chỉ kích hoạt nén và tăng `compactions` khi đồng thời thỏa `estimate_tokens(summary) + sum(messages) > threshold_tokens` và `len(messages) > keep_messages`.
- `summarize_messages` giữ hai phần riêng:
  1. Dòng `Facts: k=v; ...` ghim các fact ổn định trích từ lịch sử cũ và kế thừa từ `summary` trước đó (cập nhật khi có correction), nhờ vậy các fact ở đầu hội thoại không bị mất sau nhiều vòng compact liên tiếp.
  2. Tối đa `max_items` dòng tóm tắt ngắn (cắt gọn ~100 ký tự, khử trùng lặp tiền tố) cho các chủ đề hội thoại cũ, giữ kích thước summary bị chặn trên trong thread dài.

### 6. Luồng xử lý và cô lập user/thread trong `AdvancedAgent`

- Thực hiện đúng thứ tự trong `_reply_offline` (`lab/src/agent_advanced.py`): trích fact theo `confidence_threshold` → cập nhật `User.md` → `compact_memory.append(..., "user", message)` → đo prompt bằng `_estimate_prompt_context_tokens` (tính `User.md + summary + recent messages`, trong đó tin nhắn hiện tại chỉ tính đúng 1 lần vì đã nằm trong `recent`) → sinh `_offline_response` chỉ dựa trên hồ sơ hiện tại và ngữ cảnh thread → `compact_memory.append(..., "assistant", response)` → cộng `thread_tokens` và `thread_prompt_tokens`.
- Để tránh rò rỉ ngữ cảnh khi hai user khác nhau vô tình dùng cùng tên `thread_id`, `AdvancedAgent` khóa bộ nhớ nén theo khóa ghép `f"{user_id}::{thread_id}"` và tổng hợp lại số compaction theo `thread_id` khi gọi `compaction_count(thread_id)`.

---

## Hai bảng benchmark CP4

Nguồn log chạy thật: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt).

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3018 | 13620 | 0.00 | 1.50 | 0 | 0 |
| Advanced | 3408 | 29341 | 1.00 | 5.00 | 726 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2643 | 21949 | 0.00 | 1.50 | 0 | 0 |
| Advanced | 2774 | 9815 | 1.00 | 5.00 | 492 | 14 |

### Định nghĩa phép đo và giao thức chạy

- **Chuẩn hóa `recall_points(answer, expected)`:** Chuẩn hóa cả `answer` và từng mục trong `expected_contains` bằng `unicodedata.normalize("NFC", s).casefold()`. Khớp đủ mọi chuỗi kỳ vọng = `1.0`, khớp một phần = `0.5`, không khớp chuỗi nào hoặc `expected` rỗng = `0.0`. `expected_contains` chỉ đi vào hàm chấm, không bao giờ truyền vào agent.
- **Công thức `heuristic_quality(answer, expected)` (thang 0–5):**
  - Chuỗi rỗng hoặc toàn khoảng trắng → `0.0`.
  - Độ phủ fact (`0.0–3.0` điểm): $3.0 \times \frac{\text{số chuỗi khớp}}{|\text{expected}|}$ (hoặc `0.0` nếu `expected` rỗng).
  - Độ đầy đủ & súc tích (`0.0–1.0` điểm): `+0.5` nếu độ dài $\ge 15$ ký tự; `+0.5` nếu độ dài $\le 400$ ký tự.
  - Tính trực tiếp / trung thực (`0.0–1.0` điểm): `+1.0` nếu có ít nhất 1 chuỗi khớp và không chứa cụm từ chối (`không biết`, `chưa có thông tin`, `không nhớ`, `chưa biết`); `+0.5` nếu không khớp nhưng agent thừa nhận trung thực là thiếu thông tin thay vì bịa đặt.
  - **Giới hạn:** Đây chỉ là heuristic từ vựng + cấu trúc cho chế độ offline, không đánh giá độ tự nhiên ngữ nghĩa, khả năng suy luận hay văn phong như một LLM judge thật.
- **Phạm vi cộng token/prompt/compact và state sạch:** Mỗi suite chạy trong một `tempfile.TemporaryDirectory()` mới (thay `state_dir` bằng `dataclasses.replace`) để không phụ thuộc `state/` cũ. Sau mỗi conversation, từng câu trong `recall_questions` được hỏi ngay lập tức trên một thread mới riêng biệt; mọi bộ đếm (`agent_tokens_only`, `prompt_tokens_processed`, `compactions`) cộng gộp trên toàn bộ cả training threads lẫn recall threads; `memory_growth_bytes` bằng tổng chênh lệch kích thước `User.md` của mọi user trong suite sau trừ trước.
- **Đối chiếu tính lặp lại:** Đã chạy `python lab/src/benchmark.py` hai lần liên tiếp độc lập; hai kết quả trùng khớp hoàn toàn từng ký tự (`REPEATABLE=True`).

---

## Phân tích và test CP5

### 1. Phân tích kết quả thực nghiệm và trade-off

- **Cross-session recall qua instance mới:** Baseline đạt `0.00` ở cả hai bộ dữ liệu vì mỗi câu recall chạy trên một thread mới không có lịch sử; Advanced đạt `1.00` (14/14 ở Standard và 3/3 ở Stress), đồng thời vượt qua bài kiểm tra khởi tạo lại instance trong autograder và student test nhờ đọc trực tiếp `User.md` trên đĩa.
- **Tại sao Advanced tốn prompt tokens hơn ở hội thoại ngắn (Standard):** Ở Standard, 10 hội thoại đều ngắn (~10 lượt/hội thoại), chưa bao giờ vượt ngưỡng compact mặc định `600` tokens (`Compactions = 0`). Do đó Advanced không nén được lịch sử nào, trong khi vẫn phải đính kèm `User.md` (tăng dần lên `726` bytes, tương đương ~180 tokens) vào prompt của mọi lượt (kể cả 14 lượt recall). Kết quả là `Prompt tokens processed` của Advanced đạt `29,341` so với `13,620` của Baseline (+115%). Điều này chứng minh persistent memory luôn có **chi phí cố định (overhead)** trên mỗi lượt gọi.
- **Tác dụng của Compact Memory trên hội thoại dài (Stress):** Ở Stress (16 lượt rất dài), Baseline phải lặp lại toàn bộ lịch sử tăng dần theo bậc hai $O(N^2)$, đẩy `Prompt tokens processed` lên `21,949`. Ngược lại, Advanced kích hoạt `14` lần compaction, giữ lại đúng `keep_messages = 4` tin nhắn gần nhất kèm `summary` bị chặn kích thước, giảm `Prompt tokens processed` xuống còn `9,815` (**giảm 55.3%**, tiết kiệm `12,134` prompt tokens) trong khi vẫn duy trì recall `1.00`.
- **Memory growth và rủi ro thực tế:** `User.md` tăng lên `726` bytes (Standard) và `492` bytes (Stress). Dù nhỏ trong quy mô 10 phiên, nếu hệ thống chạy hàng trăm phiên mà không có cơ chế gộp/giới hạn hoặc decay, `User.md` sẽ phình to và đội chi phí prompt cố định ở mọi lượt. Ngoài ra, rút gọn dựa trên luật có hai rủi ro: (i) lưu nhầm fact khi gặp cách diễn đạt ẩn dụ/mập mờ mới, và (ii) summary nén theo câu đầu có thể bỏ sót chi tiết ngữ nghĩa sâu (abstraction) trong các đoạn thảo luận nhiều ý. Cuối cùng, phép đo recall bằng so khớp chuỗi (`expected_contains`) có thể cho điểm cao ngay cả khi câu trả lời liệt kê lẫn fact cũ và mới — vì vậy cần kiểm tra phủ định (`not in answer`) đối với các giá trị cũ/nhiễu trong bộ test.

### 2. Bốn test cá nhân, test ngoài dataset và bằng chứng chạy

File test: [`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py). Log chạy thật:
- Core autograder: [`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt) (`27 passed in 0.52s`)
- Student tests: [`lab/results/pytest-student.txt`](../../lab/results/pytest-student.txt) (`7 passed in 0.55s`)
- Toàn bộ suite (`python lab/tools/test_lab.py -q`): `54 passed` (20 infrastructure/frozen + 27 autograder + 7 student), `check_frozen.py`: `FROZEN OK: 39/39 protected files match`.

Tóm tắt các test cá nhân đã viết (tất cả dùng `tmp_path` độc lập và có assertion kiểm chứng đầu ra thật):
1. `test_user_markdown_read_write_edit`: kiểm tra tạo/đọc/ghi/edit một lần đầu tiên, case không tìm thấy trả `False`, `file_size` khớp byte UTF-8, tách biệt 2 user `alice`/`bob` và chặn đường dẫn `../escape` bằng `ValueError`.
2. `test_compact_trigger`: đẩy >10 lượt dài vào `CompactMemoryManager`, xác nhận `compactions >= 2`, giữ chính xác 2 tin nhắn cuối, bảo toàn fact đầu (`Minh Thư`, `Cần Thơ`) trong `summary`, và thread khác không bị ảnh hưởng.
3. `test_cross_session_recall`: dùng bộ dữ liệu mới (`Minh Thư`, `Cần Thơ`, `data engineer`, `trà đào`), kiểm tra Baseline nhớ cùng thread nhưng quên ở thread mới, còn Advanced đọc lại đúng sau khi tạo instance mới.
4. `test_compact_reduces_prompt_load_on_long_thread`: chạy 24 lượt dài trên cùng thread, xác nhận `advanced.compaction_count > 0` và `0 < advanced.prompt_token_usage < baseline.prompt_token_usage`.
5. `test_out_of_dataset_correction_noise_and_shared_thread_isolation`: kiểm tra ngoài dataset với tên/thành phố/nghề mới (`Phạm Quốc Bảo`, `Hải Phòng → Đà Lạt`, `data engineer → AI researcher`, nhiễu đi họp `Vinh`, câu đùa `ca sĩ`), đồng thời kiểm tra hai user dùng **chung một tên `thread_id`** vẫn hoàn toàn cô lập.
6. `test_bonus_b1_confidence_threshold_filters_hedged_facts` và `test_bonus_b2_controlled_memory_decay`: kiểm chứng trực tiếp hai mở rộng B1 và B2.

### 3. Lỗi thực tế đã tìm thấy, cách sửa và kiểm chứng lại

Trong quá trình đối chiếu file `User.md` và viết test ngoài dataset, đã phát hiện và sửa **3 lỗi thật**:

1. **Khớp nhầm `"nghề nghiệp ..."` trong `_extract_profession`:** Biểu thức `\bnghề\s+` ban đầu khớp luôn vào từ đầu của cụm `"nghề nghiệp mới..."`, khiến `User.md` ghi nhầm `profession: nghiệp mới nếu có ai hỏi lại` và làm recall Standard ban đầu chỉ đạt `0.82` (Stress `0.67`). **Cách sửa:** thêm negative lookahead `(?!nghiệp\b)`, yêu cầu `nghề nghiệp` phải đi kèm hệ từ `là`, và lọc tiền tố `nghiệp/mới/cũ/hiện`. Sau khi sửa, recall tăng lên `1.00` ở cả Standard và Stress.
2. **Fallback địa điểm nhận nhầm nghề nghiệp viết hoa (`"chuyển sang AI researcher"` → `location: AI`):** Phát hiện nhờ test ngoài dataset `test_out_of_dataset_correction_noise_and_shared_thread_isolation`. **Cách sửa:** nhánh fallback cho địa danh ngoài `KNOWN_LOCATIONS` trong `_extract_location` chỉ kích hoạt khi có giới từ cư trú tường minh (`sống ở`, `ở`, `nơi ở`), không bắt chuỗi viết hoa trần sau `chuyển sang`.
3. **Lệch kích thước byte CRLF trên Windows trong `UserProfileStore.write_text`:** `Path.write_text` mặc định ghi `\r\n` trên Windows nên `file_size()` lớn hơn `len(content.encode("utf-8"))` 1 byte trên mỗi dòng xuống dòng (bắt được bởi `test_user_markdown_read_write_edit`). **Cách sửa:** truyền `newline="\n"` vào `write_text`. Toàn bộ 54/54 test xanh sau khi sửa.

---

## Bonus và tự đánh giá

### Phần Bonus đã thực hiện

- **B1 — Confidence threshold (`+3`):**
  - Triển khai `extract_profile_updates_with_confidence()` trong `lab/src/memory_store.py` chấm độ tin cậy theo cường độ khẳng định (câu đính chính `0.96–0.98`, khẳng định trực tiếp `0.85–0.95`, câu dè dặt/phỏng đoán có `có lẽ`, `hình như`, `chắc là`, `có thể mình sẽ`, `đang cân nhắc` → `0.45`). `AdvancedAgent` truyền `self.config.confidence_threshold` (mặc định `0.7`) vào bước trích xuất.
  - **Đối chứng trước/sau** trong `test_bonus_b1_confidence_threshold_filters_hedged_facts`: với cùng câu `"Có lẽ mình sẽ chuyển sang sống ở Vũng Tàu."` sau khi đã biết `"Quy Nhơn"`, ở ngưỡng `0.7` fact dè dặt bị chặn và agent vẫn trả lời `Quy Nhơn`; khi hạ ngưỡng xuống `0.3`, fact dè dặt lọt qua và ghi đè thành `Vũng Tàu`.
- **B2 — Controlled memory decay (`+3`):**
  - Triển khai theo dõi metadata (`updated`, `hits`) tùy chọn (`track_decay=True`) và `UserProfileStore.apply_decay(user_id, now=..., max_age_days=30.0, min_hits_to_keep=2, protected_fields=("name",))` trong `lab/src/memory_store.py`.
  - **Kiểm chứng xác định** trong `test_bonus_b2_controlled_memory_decay` (dùng mốc thời gian cố định `2026-01-01` → `2026-02-25`, 55 ngày): `name` (trường bảo vệ) sống sót; `location` được nhắc lại 2 lần (`hits=2`) sống sót; `favorite_food` mới cập nhật 5 ngày trước sống sót; `favorite_drink` chỉ nhắc 1 lần từ 55 ngày trước bị loại bỏ, giúp kích thước `User.md` giảm thật.
  - **Tác động recall & rủi ro:** Decay giúp kìm hãm `Memory growth` và giảm token cố định theo thời gian, nhưng tiềm ẩn nguy cơ **quên nhầm fact vẫn còn đúng** (ví dụ sở thích ổn định nhưng lâu không được nhắc lại). Vì vậy thiết kế yêu cầu kết hợp ba hàng rào: bảo vệ trường cốt lõi (`protected_fields`), giữ fact lặp lại nhiều lần (`min_hits_to_keep`), và chỉ bật tường minh khi cần dọn dẹp.
- **B3 — Live mode:** **Không thực hiện** chạy live trong bản nộp này (không dùng API key/dịch vụ ngoài; vẫn giữ phương thức `_maybe_build_langchain_agent` gọi `build_chat_model(self.config.model)` theo interface scaffold).

### Bảng tự đánh giá theo Rubric

| Nhóm | Tiêu chí | Tự chấm | Căn cứ |
| --- | --- | ---: | --- |
| Core | C1 — Estimator dùng chung, ổn định | 5 / 5 | `estimate_tokens`, pass nhóm `cp1` |
| Core | C2 — CRUD hồ sơ và đường dẫn user | 10 / 10 | `UserProfileStore`, pass test CRUD/isolation/path containment + LF nhất quán |
| Core | C3 — Compact có tác dụng | 15 / 15 | `CompactMemoryManager` + `summarize_messages`, giữ recent & fact cũ, giảm 55.3% prompt ở Stress |
| Core | C4 — Baseline và counter | 10 / 10 | `BaselineAgent`, nhớ cùng thread, quên thread mới, không tạo `User.md`, pass `cp2` |
| Core | C5 — Persistent recall | 15 / 15 | `AdvancedAgent`, đọc lại từ `User.md` sau restart, recall 1.00 cả 2 suite, pass `cp3` |
| Core | C6 — Correction, nhiễu, tách user | 10 / 10 | Pass autograder correction/noise/isolation + test ngoài dataset dùng chung `thread_id` |
| Core | C7 — Định nghĩa chỉ số | 10 / 10 | Đủ 6 cột, recall 0/0.5/1 NFC+casefold, quality 0–5 rõ công thức & giới hạn |
| Core | C8 — Giao thức benchmark | 10 / 10 | Pass SpyAgent test, state tạm sạch, chạy 2 lần lặp lại tuyệt đối |
| Core | C9 — Test cá nhân | 5 / 5 | 4 test bắt buộc + 3 test mở rộng có assertion thật, 7/7 pass |
| Core | C10 — Báo cáo và bằng chứng | 10 / 10 | Đúng tên `2A202603781_TrinhTuanPhong.md`, đủ 2 bảng, phân tích, log thật, khai báo AI |
| **Tổng bắt buộc** | **C1–C10** | **100 / 100** | **54/54 test pass, 39/39 FROZEN OK** |
| Bonus | B1 — Confidence threshold | 3 / 3 | Có đối chứng ngưỡng 0.7 vs 0.3 trên câu dè dặt & khẳng định |
| Bonus | B2 — Controlled memory decay | 3 / 3 | Có test thời gian + tần suất xác định và phân tích rủi ro quên nhầm |
| Bonus | B3 — Live mode | 0 / 4 | Không thực hiện live API để đảm bảo bài nộp thuần offline, không secret |
| **Tổng bonus** | **B1–B3** | **6 / 10** | Ghi tách riêng, không cộng vào điểm bắt buộc |

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI và phần hỗ trợ:** Sử dụng trợ lý lập trình AI (Antigravity / Gemini) hỗ trợ rà soát yêu cầu trong `docs/`, gợi ý cấu trúc tách mệnh đề xử lý correction/nhiễu tiếng Việt, viết test mở rộng ngoài dataset, chẩn đoán 3 lỗi thực tế (regex `nghề nghiệp`, fallback `chuyển sang AI`, và CRLF trên Windows) và biên tập cấu trúc báo cáo.
- **Cách tự kiểm chứng:** Mọi kết quả đều được kiểm chứng bằng cách chạy trực tiếp trên máy: `python lab/tools/check_frozen.py` (39/39), `python lab/tools/test_lab.py -q` (54/54), đọc trực tiếp nội dung `User.md` sinh ra sau từng hội thoại để phát hiện lỗi trích xuất, và chạy `python lab/src/benchmark.py` hai lần độc lập để xác nhận tính lặp lại.
- **Tài liệu tham khảo:** Các tài liệu chính thức trong thư mục `docs/` của repo đề bài (`RULES.md`, `CHECKPOINTS.md`, `contracts.md`, `RUBRIC.md`, `SUBMISSION.md`, `student_guide.md`) và tài liệu thư viện chuẩn Python (`pathlib`, `unicodedata`, `tempfile`, `dataclasses`, `re`).
- **Khó khăn và quyết định thiết kế có thể tự giải thích:**
  - *Khó khăn lớn nhất:* Phân biệt câu đính chính thật với nhiễu ngữ cảnh tiếng Việt (nơi đi họp, câu đùa, câu hỏi có chứa địa danh cũ) mà không hardcode theo bộ dữ liệu mẫu. Quyết định giải quyết bằng cách tách mệnh đề theo liên từ đối lập (`nhưng`, `chứ`, `dù`, `,`), loại mệnh đề mang dấu hiệu phủ định/tạm thời/đùa trước khi trích xuất, thay vì bắt toàn câu bằng một regex duy nhất.
  - *Quyết định bảo toàn fact khi compact nhiều lần:* Thay vì chỉ nối câu đầu của các lượt cũ rồi cắt bớt (sẽ làm mất tên/nơi ở giới thiệu từ lượt 1 sau vài lần nén), `summarize_messages` tách dòng `Facts:` cố định ở đầu summary và chỉ xoay vòng các dòng chủ đề phụ theo `max_items`, cân bằng tốt giữa độ nhỏ gọn của prompt và khả năng giữ thông tin cốt lõi.
