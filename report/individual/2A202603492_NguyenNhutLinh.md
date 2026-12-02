# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Nhựt Linh
- **MSSV:** 2A202603492
- **Link repo:** [K5-L3A-Track3-Day18-NguyenNhutLinh-2A202603492-MemorySystems4Agent](https://github.com/codenhenhe/K5-L3A-Track3-Day18-NguyenNhutLinh-2A202603492-MemorySystems4Agent.git)
- **Commit của code đã kiểm chứng.** [4706982](https://github.com/codenhenhe/K5-L3A-Track3-Day18-NguyenNhutLinh-2A202603492-MemorySystems4Agent/commit/4706982bafa3b34fb2b3682c1d923cce6be6511f)
- **Môi trường thực tế:** Linux, Python `3.14.4`, virtualenv `.venv`
- **Lệnh cài đặt và chạy kiểm chứng:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install -r lab/config/requirements.txt
  set -o pipefail
  python lab/tools/check_frozen.py
  python lab/tools/test_lab.py --smoke -q
  python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
  python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
  python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
  python lab/tools/test_lab.py -q
  ```

---

## Thiết kế CP1–CP3

### 1. Ba lớp memory và tách biệt dữ liệu
- **Within-session memory (`BaselineAgent` & phần recent của `AdvancedAgent`):**
  - `BaselineAgent` (`lab/src/agent_baseline.py`) chỉ lưu hội thoại trong `self.sessions[thread_id]` (`SessionState`), không tạo hay đọc `User.md`, nên quên hoàn toàn khi chuyển sang `thread_id` mới.
  - `AdvancedAgent` dùng khóa chứa độ dài của `user_id`, toàn bộ ID và `thread_id`. Hai người dùng có thể dùng cùng tên thread mà vẫn có lịch sử và summary riêng.
  - Khi trả lời offline, Advanced kết hợp dữ kiện từ summary, tin nhắn gần nhất và hồ sơ. Dữ kiện trong hồ sơ được ưu tiên vì có thể đã được đính chính ở thread khác.
- **Persistent profile (`UserProfileStore` trong `lab/src/memory_store.py`):**
  - Mỗi `user_id` ánh xạ tới một file riêng `<state_dir>/profiles/<folder>/User.md` với định dạng Markdown `- **<field>**: <value>`.
  - `path_for()` từ chối ID không an toàn, dùng SHA-256 đầy đủ của chuỗi ID gốc và kiểm tra đường dẫn sau khi resolve. ID khác hoa/thường, khoảng trắng hoặc ký tự Unicode có đường dẫn riêng.
  - Bản ghi cũ được đọc khi dòng đầu xác nhận đúng chủ sở hữu. Lần ghi tiếp theo lưu vào đường dẫn mới. Hồ sơ Markdown cũ thiếu dòng xác nhận chủ sở hữu cần được nhập lại thủ công.
  - Hỗ trợ `read_text()`, `write_text()`, `edit_text()` (thay tối đa 1 lần, trả `bool`), `file_size()`, `facts()` và `upsert_facts()`.
- **Compact memory (`CompactMemoryManager`, `summarize_messages()`, `_merge_summaries()` trong `lab/src/memory_store.py`):**
  - `estimate_tokens(text)` bỏ khoảng trắng ở hai đầu, trả `0` nếu rỗng và ước lượng theo `(len(stripped) + 3) // 4`.
  - Khi tổng token của summary và tin nhắn vượt ngưỡng, manager chuyển phần cũ vào summary, hợp nhất dữ kiện đã giữ từ lần nén trước và tăng `compactions` cho thread đó. Tin nhắn hiện tại được giữ nguyên văn tới lúc trả lời để được tính đúng một lần, kể cả khi cấu hình giữ 0 tin nhắn gần nhất.

### 2. Trích xuất fact, xử lý correction và lọc nhiễu (`extract_profile_updates()`)
- Tách câu bằng `split_sentences()`, loại bỏ câu hỏi và câu meta (`?`, `là gì`, `nhắc lại`, `hỏi lại`, `đừng lấy`, `ví dụ cũ`, câu điều kiện `nếu ...`).
- Tách mệnh đề theo `,`, `;`, `nhưng`, `chứ` (không tách qua từ `còn` để tránh làm đứt cụm phủ định `không còn ở ...`).
- Bỏ qua mệnh đề chứa phủ định hoặc nhiễu như chuyến đi họp. Với “đó chỉ là câu đùa”, bỏ cả mệnh đề vừa bị rút lại. Một bữa ăn chỉ được ghi thành món yêu thích khi người dùng bày tỏ sở thích.
- Trích xuất 8 trường (`name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`) và ghi đè theo khóa trong `UserProfileStore.upsert_facts()` khi có đính chính mới hơn.

---

## Hai bảng benchmark CP4

Số liệu chạy trên bản sao sạch, từ [log benchmark](../../lab/results/benchmark.txt).

### Standard Benchmark (`lab/raw-data/conversations.json` — 10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 3530 | 15792 | 0.00 | 1.07 | 0 | 0 |
| Advanced | 2923 | 20138 | 1.00 | 5.00 | 310 | 0 |

### Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json` — 1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 2750 | 22826 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2712 | 9463 | 1.00 | 5.00 | 299 | 18 |

### Giao thức đo và công thức đánh giá
- **Công thức `heuristic_quality(answer, expected)` (thang 0–5):**
  - `0.0` nếu `answer` rỗng.
  - Tối đa `3.0` điểm từ `3.0 * recall_points(answer, expected)`.
  - `+1.0` điểm nếu câu trả lời không rơi vào mẫu né tránh/chưa biết (`không biết`, `chưa có thông tin`, `chưa rõ`).
  - `+1.0` điểm nếu độ dài `<= 300` ký tự (hoặc `+0.5` nếu dài hơn `300` ký tự).
  - *Giới hạn:* đây là heuristic đo độ khớp từ khóa và độ gọn, không thay thế đánh giá ngữ nghĩa của LLM thật.
- **Chuẩn hóa recall (`recall_points`):** chuẩn hóa Unicode `NFC` + `casefold()`, đủ toàn bộ chuỗi kỳ vọng = `1.0`, có một phần = `0.5`, không có hoặc `expected` rỗng = `0.0`.
- **Phạm vi cộng chỉ số:** mỗi câu recall chạy trên một `thread_id` mới riêng (`<conv_id>::recall::<idx>`); tổng `Agent tokens only`, `Prompt tokens processed` và `Compactions` cộng cả training thread và recall thread.
- **State sạch và tính lặp lại.** Mỗi suite dùng thư mục tạm riêng. Hai lần chạy benchmark trên bản sao không có `.env` cho output giống nhau từng byte.

---

## Phân tích và test CP5

### Phân tích hành vi và trade-off
1. **Recall qua thread và instance mới.** Benchmark hỏi lại trên thread mới và đo recall `1.00` ở cả hai suite cho Advanced, so với `0.00` cho Baseline. Test cá nhân kiểm tra thêm việc tạo instance mới cùng `state_dir` và đọc lại dữ kiện từ `User.md`.
2. **Chi phí prompt ở Standard.** Không lượt nào kích hoạt compact. Advanced nạp thêm `User.md` ở mỗi lượt, kể cả lượt recall, nên tổng prompt là `20138` token ước lượng, cao hơn mức `15792` của Baseline.
3. **Lợi ích compact ở thread dài (Stress):** khi hội thoại có nhiều lượt rất dài, `BaselineAgent` phải mang toàn bộ lịch sử qua từng lượt (`22826` prompt tokens). `AdvancedAgent` kích hoạt `18` lần compact, giữ lại phần recent và summary ngắn gọn, giảm prompt load xuống còn `9463` tokens (giảm ~58.5%).
4. **Rủi ro & giới hạn của mô phỏng offline:**
   - **Memory growth:** `User.md` tăng kích thước theo số trường thu thập (`+310` bytes ở Standard, `+299` bytes ở Stress).
   - **Fact sai / summary mất thông tin:** nếu rule regex trích sai fact hoặc giữ nhiễu, fact sai sẽ nằm dai dẳng trong `User.md` qua nhiều phiên; khi nén nhiều lần, phần snippet chi tiết ngoài `Facts:` có thể bị lược bỏ.
   - **Giới hạn so khớp chuỗi:** recall chấm theo `expected_contains` nên không phát hiện được trường hợp câu trả lời vừa chứa từ khóa đúng vừa chứa thông tin thừa hoặc diễn đạt gượng; tuy nhiên các test correction đã kiểm tra bổ sung điều kiện *không chứa* giá trị cũ.

### Bộ test cá nhân (`lab/tests/student/test_agents.py`)
- `test_user_markdown_read_write_edit`: kiểm tra tạo, đọc, ghi, sửa 1 lần (`edit_text` trả `True`/`False`), cô lập giữa `alice` và `bob`, và `file_size`.
- `test_compact_trigger`: kiểm tra kích hoạt compact khi vượt ngưỡng, giữ đúng `keep_messages` tin gần nhất, bảo toàn fact `"Minh Tâm"` trong `summary` và tách biệt thread khác.
- `test_cross_session_recall`: đối chứng `BaselineAgent` (quên ở thread mới, `memory_file_size == 0`) với `AdvancedAgent` (tạo lại instance vẫn nhớ qua thread mới).
- `test_compact_reduces_prompt_load_on_long_thread`: kiểm tra `AdvancedAgent` kích hoạt compact và có `prompt_token_usage` nhỏ hơn `BaselineAgent` trên thread 24 lượt dài.
- `test_correction_and_noise_isolation_outside_dataset` (ca ngoài dataset): kiểm tra đính chính nơi ở (`Hải Phòng` → `Quy Nhơn`), lọc nhiễu đi họp (`Bangkok`), trích nghề nghiệp đi kèm (`data engineer`) và cô lập giữa `user_x` và `user_y`.
- Bốn test hồi quy kiểm tra ID từng dùng chung hồ sơ, bữa ăn và câu đùa, truy xuất qua recent/summary khi chưa có hồ sơ, và tính tin nhắn hiện tại đúng một lần khi giữ 0 tin nhắn gần nhất.

### Lỗi đã phát hiện và khắc phục trong quá trình làm
- **Lỗi 1:** Khi tách mệnh đề theo từ `"còn"`, câu đính chính `"không còn ở Đà Nẵng"` bị cắt đôi thành `"không"` và `"ở Đà Nẵng"`, làm mất ngữ cảnh phủ định và ghi nhầm `Đà Nẵng` vào `User.md`. **Cách sửa:** bỏ `"còn"` khỏi regex tách mệnh đề trong `extract_profile_updates()`.
- **Lỗi 2:** Câu ghép `"đang sống ở Hải Phòng và làm data engineer"` khiến regex địa điểm nuốt phần sau, bỏ sót nghề nghiệp. **Cách sửa:** bổ sung cụm `"và làm"` vào pattern trích `profession` trong `_extract_from_clause()`.
- **Lỗi 3.** Câu “Trưa mình ăn bún bò” từng ghi đè món yêu thích. Quy tắc mới yêu cầu có ý bày tỏ sở thích. Test dùng cơm tấm, bún bò và bánh xèo để kiểm tra cả trường hợp giữ và cập nhật.
- **Bằng chứng kiểm lại.** Core đạt **27 test pass**, test cá nhân đạt **12 test pass**, smoke đạt **20 test pass** và toàn bộ đạt **59 test pass**. Checker xác nhận **39/39 file khóa**. [Log core](../../lab/results/pytest-core.txt) · [Log test cá nhân](../../lab/results/pytest-student.txt)

---

## Bonus và tự đánh giá

- **B1 · Confidence threshold (+3).** Test so sánh ngưỡng `0.0` và `0.7`. Ở ngưỡng `0.7`, câu phỏng đoán không ghi đè địa điểm đã xác nhận, trong khi dữ kiện chắc chắn vẫn được lưu.
- **B2 · Memory decay (+3).** Bật bằng `enable_memory_decay(ttl_turns=3)`. Test đối chứng cho cùng một chuỗi lượt thấy đồ uống cũ hết hạn ở agent có decay và vẫn được nhắc lại ở agent đối chứng. Tên được bảo vệ và trường được nhắc lại được làm mới hạn. Cách đếm theo lượt có thể làm quên cả sở thích vẫn đúng nếu người dùng không nhắc lại. Bộ đếm khởi tạo lại khi tạo instance mới.
- **B3 · Live mode (chờ đối chiếu lại provider thật).** Baseline dùng LangChain với lịch sử trong thread. Advanced gửi hồ sơ của đúng user, summary và phần recent đến provider đã cấu hình. Test cá nhân dùng model mô phỏng để xác nhận nội dung gửi đi, tách user và ghi nhận input token do provider trả về. Cả hai agent cũng đã được chạy qua LangChain với model giả ngay trên máy. Log OpenRouter hiện có ghi phép đối chiếu trước lần sửa này. [Log live trước khi sửa](../../lab/results/bonus-live.txt)
- **Tự đánh giá bonus · 6/10.** Ghi nhận B1 và B2 từ test đối chứng. B3 có kiểm chứng local, còn thiếu phép chạy lại provider thật trên phiên bản hiện tại.
- **Tự đánh giá phần bắt buộc · 100/100 sau khi gắn SHA của code đã chạy.**
  - `C1` (5/5): `estimate_tokens()` ổn định, trả `0` khi rỗng, dùng chung cho cả 2 agent và compact manager.
  - `C2` (10/10): `UserProfileStore` hỗ trợ đọc/ghi/sửa 1 lần, cô lập user và chặn path traversal.
  - `C3` (15/15): `CompactMemoryManager` giữ đúng recent messages, bảo toàn facts qua nhiều lần nén, tăng counter theo thread và giảm rõ rệt prompt load trên luồng dài.
  - `C4` (10/10): `BaselineAgent` chỉ nhớ trong thread, quên ở thread mới, không tạo `User.md`, đếm đủ token hội thoại và prompt.
  - `C5` (15/15): `AdvancedAgent` nhớ qua instance mới từ `User.md`, prompt tính đủ profile + summary + recent.
  - `C6` (10/10): xử lý đúng correction, bỏ câu hỏi/nhiễu và cô lập user kể cả khi trùng `thread_id`.
  - `C7` (10/10): đủ 6 chỉ số, recall chuẩn hóa NFC/`casefold()`, quality heuristic trong `[0, 5]` có ghi công thức và giới hạn.
  - `C8` (10/10): chạy đúng giao thức trên cả 2 dataset với state tạm sạch, lặp lại 100% giữa hai lần chạy.
  - `C9` (5/5): hoàn thiện đủ 4 test cốt lõi và các ca hồi quy ngoài dataset trong `lab/tests/student/test_agents.py`.
  - `C10` (10/10): đổi tên báo cáo đúng quy định, lưu đủ 3 log chạy thật trong `lab/results/`, phân tích đầy đủ trade-off và khai báo minh bạch.
- **Giới hạn còn lại.** Chuẩn hóa “gọn” thành “ngắn gọn” giúp hai câu recall về phong cách đạt đủ điểm. Cách trích dựa trên mẫu tiếng Việt vẫn có thể bỏ sót từ đồng nghĩa hoặc cập nhật có nhiều mệnh đề.

Chạy `python lab/tools/test_lab.py lab/tests/student/test_bonus.py -q` để tái hiện test bonus local. Để đo B3 với provider thật, cài `lab/config/requirements-live.txt` trong môi trường riêng và cấu hình provider qua biến môi trường. Dùng cùng hai lượt trên state tạm riêng cho mỗi chế độ.

```bash
PYTHONPATH=lab/src python - <<'PY'
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config

config = load_config()
if not config.live_mode:
    raise SystemExit("Cần bật live mode và cấu hình provider qua biến môi trường.")
print(f"Provider: {config.model.provider} | Model: {config.model.model_name}")
with TemporaryDirectory(prefix="day18-live-demo-") as root:
    for mode in ("offline", "live"):
        for agent_class in (BaselineAgent, AdvancedAgent):
            state_dir = Path(root) / mode / agent_class.__name__
            agent = agent_class(
                replace(config, state_dir=state_dir), force_offline=(mode == "offline")
            )
            agent.reply("demo", "learn", "Mình tên là Minh Khôi. Mình sống ở Huế. Mình làm MLOps engineer.")
            result = agent.reply("demo", "recall", "Mình tên gì, ở đâu và làm nghề gì?")
            tokens = sum(agent.token_usage(thread) for thread in ("learn", "recall"))
            prompt = sum(agent.prompt_token_usage(thread) for thread in ("learn", "recall"))
            print(mode, agent_class.__name__, result["response"], tokens, prompt, agent.memory_file_size("demo"))
PY
```

Phép đo offline dùng token ước lượng. Live có thể lấy số token đầu vào do provider báo về, đồng thời phát sinh chi phí và độ trễ theo model, prompt và số lượt. Hồ sơ trong prompt live được gửi tới provider. Phép thử dùng dữ liệu mẫu và log chỉ hiển thị tên model, phản hồi và số liệu.

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI hỗ trợ.** Dùng trợ lý AI trong IDE để hỗ trợ cấu trúc code và rà soát tiếng Việt. Dùng Codex để đối chiếu `origin/main`, sửa lỗi định danh và bộ nhớ, viết test hồi quy và cập nhật báo cáo từ log. Kết quả core và benchmark được kiểm chứng trên bản sao sạch.
- **Tài liệu tham khảo:** `README.md`, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/exercises.md`, `docs/SUBMISSION.md` trong repo đề bài.
- **Khó khăn:** Thiết kế rule trích xuất fact tiếng Việt không dùng LLM sao cho vừa nhận đúng đính chính tự nhiên (`chuyển sang`, `không còn ở ...`) vừa không bắt nhầm câu hỏi tu từ hay nhiễu ngữ cảnh; giải quyết bằng tách câu/mệnh đề có thứ tự ưu tiên và kiểm thử chéo trên cả 2 dataset lẫn ca ngoài dataset.
