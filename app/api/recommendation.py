"""Main recommendation endpoint — the core API"""
import logging
import numpy as np
from fastapi import APIRouter

from app.schemas.request import RecommendationRequest
from app.schemas.response import (
    RecommendationResponse, RecommendationData, SkillTips,
    LearningPath, Milestone, NudgeMessage, MaterialSuggestion
)
from app.core.cefr_mapping import (
    band_to_cefr, normalize_target, get_gap_description
)
from app.ml.predictor import predict_score
from app.ml.weakness import detect_weakness
from app.ml.time_estimator import estimate_time_to_target
from app.llm.gemini_client import gemini_client

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend(req: RecommendationRequest):
    """
    Generate full recommendation for a student.
    Called by tungtung-be proxy service.
    
    Pipeline:
        1. Handle empty data (onboarding students)
        2. ML: Score prediction (XGBoost)
        3. ML: Weakness detection (K-Means)
        4. ML: Time-to-target estimation
        5. LLM: Personalized tips per skill (Gemini Flash)
        6. LLM: Learning path narrative
        7. LLM: Nudge message (if inactive)
    """
    skill_scores = req.skill_scores
    target_band = normalize_target(req.target_band, req.target_cefr)
    
    # ── 0. Handle students with NO test data ─────────────────────────
    if not skill_scores:
        return _build_onboarding_response(req, target_band)
    
    # ── 1. Score Prediction ──────────────────────────────────────────
    prediction = predict_score(
        skill_scores=skill_scores,
        attendance_rate=req.attendance_rate,
        days_enrolled=req.days_enrolled,
        target_band=target_band,
        score_history=req.score_history,
        exam_type=req.exam_type
    )
    predicted_band = prediction["predicted_band"]
    predicted_cefr = band_to_cefr(predicted_band)
    confidence = prediction["confidence"]
    
    # Current average
    current_band = round(np.mean(list(skill_scores.values())), 1) if skill_scores else 0.0
    current_cefr = band_to_cefr(current_band)
    target_cefr = req.target_cefr or band_to_cefr(target_band)
    
    # ── 2. Weakness Detection ────────────────────────────────────────
    weakness = detect_weakness(skill_scores)
    weakest_skill = weakness["weakest_skill"]
    weak_areas = weakness["weak_areas"]
    pattern = weakness["pattern"]
    
    # ── 3. Time Estimation ───────────────────────────────────────────
    time_est = estimate_time_to_target(
        skill_scores=skill_scores,
        attendance_rate=req.attendance_rate,
        days_enrolled=req.days_enrolled,
        target_band=target_band,
        score_history=req.score_history,
        exam_type=req.exam_type
    )
    estimated_weeks = time_est["estimated_weeks"]
    
    # ── 4. Determine Recommendation Type ─────────────────────────────
    if req.days_since_last_activity >= 3:
        rec_type = "nudge"
    elif all(s >= target_band for s in skill_scores.values()) and skill_scores:
        rec_type = "mock_exam"
    else:
        rec_type = "daily_practice"
    
    # ── 5. LLM: Generate Structured Tips ─────────────────────────────
    tips_dict = await gemini_client.generate_tips(
        skill_scores=skill_scores,
        weakest_skill=weakest_skill,
        weak_areas=weak_areas,
        pattern=pattern,
        target_band=target_band,
        recent_feedback=req.recent_ai_feedback,
        learning_signals=req.learning_signals,
    )
    
    # ── 6. Build Learning Path ───────────────────────────────────────
    milestones = _build_milestones(current_band, target_band, estimated_weeks, weakest_skill)
    
    # LLM: Generate narrative
    narrative = await gemini_client.generate_learning_path_narrative(
        current_band=current_band,
        target_band=target_band,
        milestones=[m.model_dump() for m in milestones],
        weakest_skill=weakest_skill,
        estimated_weeks=estimated_weeks,
        learning_signals=req.learning_signals,
    )
    
    # ── 7. Nudge (if inactive) ───────────────────────────────────────
    nudge = None
    if req.days_since_last_activity >= 3:
        nudge_text = await gemini_client.generate_nudge(
            days_inactive=req.days_since_last_activity,
            current_band=current_band,
            target_band=target_band,
            weakest_skill=weakest_skill
        )
        if nudge_text:
            urgency = "high" if req.days_since_last_activity >= 7 else "medium"
            nudge = NudgeMessage(
                message=nudge_text,
                days_inactive=req.days_since_last_activity,
                urgency=urgency
            )
    
    # ── 8. Build Title ───────────────────────────────────────────────
    title_map = {
        "daily_practice": f"Luyện {_skill_vn(weakest_skill)} — Band {round(current_band + 0.5, 1)}",
        "mock_exam": "Full Mock Exam — Bạn đã sẵn sàng!",
        "nudge": "Quay lại luyện tập nào! 💪"
    }
    
    # ── 9. Build difficulty ──────────────────────────────────────────
    weakest_score = skill_scores.get(weakest_skill, current_band)
    if weakest_score < 4.0:
        difficulty = "easy"
    elif weakest_score < 6.0:
        difficulty = "medium"
    else:
        difficulty = "hard"
    
    gap_desc = get_gap_description(current_band, target_band, target_cefr)
    
    return RecommendationResponse(
        predicted_band=predicted_band,
        predicted_cefr=predicted_cefr,
        weakest_skill=weakest_skill,
        estimated_weeks=estimated_weeks,
        confidence=confidence,
        current_band=current_band,
        current_cefr=current_cefr,
        target_band=target_band,
        target_cefr=target_cefr,
        gap_description=gap_desc,
        recommendation_type=rec_type,
        recommendation_data=RecommendationData(
            title=title_map.get(rec_type, "Gợi ý hôm nay"),
            skill=weakest_skill,
            difficulty=difficulty,
            suggested_test_ids=req.suggested_test_ids if hasattr(req, 'suggested_test_ids') else [],
            tips=SkillTips(**tips_dict),
            materials=[]
        ),
        learning_path=LearningPath(
            estimated_weeks=estimated_weeks,
            milestones=milestones,
            narrative=narrative
        ),
        nudge=nudge
    )


def _build_onboarding_response(req: RecommendationRequest, target_band: float) -> RecommendationResponse:
    """
    Special response for students with NO test history.
    Instead of generating nonsensical predictions, return an onboarding guide.
    """
    target_cefr = req.target_cefr or band_to_cefr(target_band)
    
    return RecommendationResponse(
        predicted_band=0.0,
        predicted_cefr="N/A",
        weakest_skill="unknown",
        estimated_weeks=0,
        confidence=0.0,
        current_band=0.0,
        current_cefr="N/A",
        target_band=target_band,
        target_cefr=target_cefr,
        gap_description="Chưa có đủ dữ liệu để phân tích. Hãy hoàn thành bài kiểm tra đầu tiên!",
        recommendation_type="onboarding",
        recommendation_data=RecommendationData(
            title="Bắt đầu hành trình IELTS của bạn! 🚀",
            skill="unknown",
            difficulty="easy",
            suggested_test_ids=req.suggested_test_ids if hasattr(req, 'suggested_test_ids') else [],
            tips=SkillTips(
                reading=[
                    "Bắt đầu đọc 1 bài báo tiếng Anh ngắn mỗi ngày (BBC Learning English).",
                    "Luyện kỹ năng skimming: đọc lướt bài trong 2 phút để nắm ý chính."
                ],
                listening=[
                    "Nghe podcast 6 Minute English (BBC) mỗi ngày — ngắn gọn, dễ hiểu.",
                    "Xem video TED-Ed có phụ đề tiếng Anh, tập nghe không nhìn sub."
                ],
                writing=[
                    "Viết nhật ký tiếng Anh 5-10 câu mỗi ngày để tạo thói quen.",
                    "Đọc 1 bài mẫu IELTS Writing Task 2 và phân tích cấu trúc bài."
                ],
                speaking=[
                    "Tập tự giới thiệu bản thân bằng tiếng Anh trong 1 phút.",
                    "Thu âm giọng nói mỗi ngày và so sánh với native speakers."
                ],
                overall=[
                    "Hoàn thành bài kiểm tra đầu tiên trên hệ thống để AI phân tích trình độ và đưa lộ trình chi tiết hơn!"
                ]
            ),
            materials=[]
        ),
        learning_path=LearningPath(
            estimated_weeks=0,
            milestones=[],
            narrative=(
                f"Chào mừng bạn đến với hành trình chinh phục IELTS! "
                f"Mục tiêu của bạn là band {target_band} ({target_cefr}). "
                f"Hãy bắt đầu bằng cách hoàn thành bài kiểm tra đầu tiên — "
                f"AI sẽ phân tích điểm mạnh/yếu và tạo lộ trình cá nhân hóa cho bạn."
            )
        ),
        nudge=None
    )


def _build_milestones(current_band: float, target_band: float, estimated_weeks: int, weakest_skill: str = "unknown") -> list:
    """Build monthly milestones from current to target with detailed tasks and rationale"""
    months = max(1, estimated_weeks // 4)
    milestones = []
    
    gap = target_band - current_band
    if gap <= 0:
        return [Milestone(
            month=1,
            target_band=target_band,
            target_cefr=band_to_cefr(target_band),
            focus="Duy trì và ôn luyện toàn diện",
            rationale="Bạn đã đạt mục tiêu đầu ra. Giai đoạn này tập trung duy trì phản xạ tiếng Anh, ôn luyện toàn diện 4 kỹ năng và thực hành các bài thi thử nâng cao để nâng cấp điểm số vượt kỳ vọng.",
            tasks=[
                "Tuần 1: Thực hành giải 2 đề thi thử Listening & Reading để duy trì tốc độ và sự tập trung.",
                "Tuần 2: Viết 1 bài Writing Task 2 theo các chủ đề nâng cao và rà soát lỗi ngữ pháp cùng AI/Giáo viên.",
                "Tuần 3: Thực hành luyện nói full 3 phần Speaking, ghi âm lại để kiểm tra độ trôi chảy và từ vựng.",
                "Tuần 4: Làm một bài Full Mock Exam để tự tin bước vào kỳ thi thật với tâm lý vững vàng nhất."
            ]
        )]
    
    # Custom content library for phases, tailored to weakest_skill
    phase_data = {
        1: {
            "focus": "Grammar + Vocabulary cơ bản",
            "rationales": {
                "reading": "Tập trung xây dựng vốn từ vựng học thuật cơ bản (Academic Word List) và học cách phân tích cấu trúc câu phức để cải thiện tốc độ đọc hiểu.",
                "listening": "Tập trung nhận diện các hiện tượng âm thanh (nối âm, nuốt âm, trọng âm) và học từ vựng theo chủ đề quen thuộc.",
                "writing": "Tập trung học viết câu đúng ngữ pháp, tránh lỗi câu chạy (run-on) hoặc thiếu thành phần, và làm quen với cấu trúc câu ghép/phức.",
                "speaking": "Tập trung cải thiện phát âm cơ bản (bảng phiên âm IPA) và phản xạ trả lời các câu hỏi Part 1 đơn giản.",
                "default": "Củng cố nền tảng ngữ pháp cốt lõi và tích lũy từ vựng học thuật cơ bản để chuẩn bị cho việc làm quen với cấu trúc đề thi."
            },
            "tasks": {
                "reading": [
                    "Tuần 1: Học và thực hành 4 thì cơ bản thường gặp nhất; học 50 từ vựng chủ đề Giáo dục.",
                    "Tuần 2: Luyện kỹ năng đọc lướt (skimming) và quét (scanning) qua các bài đọc ngắn để nắm ý chính.",
                    "Tuần 3: Phân tích cấu trúc câu phức, câu ghép trong bài đọc mẫu và học cách xác định từ khóa câu hỏi.",
                    "Tuần 4: Ôn tập từ vựng học thuật và làm bài kiểm tra đọc hiểu ngắn (20 phút)."
                ],
                "listening": [
                    "Tuần 1: Luyện phát âm chuẩn bảng phiên âm quốc tế IPA để nhận dạng âm thanh chính xác khi nghe.",
                    "Tuần 2: Thực hành nghe chép chính tả (dictation) các đoạn hội thoại ngắn 1-2 phút hàng ngày.",
                    "Tuần 3: Học cách nhận diện các hiện tượng nối âm, nuốt âm và biến âm phổ biến trong tiếng Anh.",
                    "Tuần 4: Luyện tập nghe số, chữ cái, ngày tháng và điền từ đơn giản ở Listening Section 1."
                ],
                "writing": [
                    "Tuần 1: Ôn tập cấu trúc câu đơn, câu ghép và cách sử dụng liên từ (and, but, so, because) chính xác.",
                    "Tuần 2: Học cách viết câu phức với các mệnh đề quan hệ và mệnh đề trạng ngữ chỉ thời gian, nhượng bộ.",
                    "Tuần 3: Luyện tập paraphrase (viết lại câu) bằng từ đồng nghĩa và thay đổi cấu trúc ngữ pháp.",
                    "Tuần 4: Viết các đoạn văn ngắn 50-80 từ bày tỏ ý kiến cá nhân và tự kiểm tra lỗi ngữ pháp cơ bản."
                ],
                "speaking": [
                    "Tuần 1: Luyện phát âm chuẩn các nguyên âm và phụ âm trong IPA; thu âm và so sánh với người bản xứ.",
                    "Tuần 2: Luyện trả lời các chủ đề quen thuộc của Speaking Part 1 (Hometown, Study, Work) trong 3-4 câu.",
                    "Tuần 3: Học cách sử dụng các từ đệm (fillers) tự nhiên để giảm ngập ngừng khi nói tiếng Anh.",
                    "Tuần 4: Tập quay video trả lời 5 câu hỏi Speaking Part 1 ngẫu nhiên và tự đánh giá độ trôi chảy."
                ],
                "default": [
                    "Tuần 1: Ôn tập 4 thì cơ bản (Hiện tại đơn, Hiện tại hoàn thành, Quá khứ đơn, Tương lai đơn).",
                    "Tuần 2: Học cấu trúc câu phức, câu ghép và cách sử dụng các từ nối quan hệ mạch lạc.",
                    "Tuần 3: Tích lũy 100 từ vựng cốt lõi theo các chủ đề phổ biến (Education, Technology, Environment).",
                    "Tuần 4: Làm bài kiểm tra ngữ pháp và từ vựng tổng hợp để đánh giá mức độ tiếp thu."
                ]
            }
        },
        2: {
            "focus": "Reading + Listening tăng tốc",
            "rationales": {
                "reading": "Đi sâu vào các dạng bài Reading khó như Matching Headings, True/False/Not Given và rèn luyện kỹ thuật quản lý thời gian.",
                "listening": "Tăng cường luyện nghe chép chính tả (dictation) và luyện tập dạng bài Multiple Choice, Map Labeling.",
                "writing": "Làm quen với Writing Task 1, cách phân tích biểu đồ và viết câu so sánh số liệu chuẩn xác.",
                "speaking": "Tập trung phát triển ý tưởng cho các chủ đề Speaking Part 2 thông dụng bằng sơ đồ tư duy.",
                "default": "Phát triển chiến thuật làm bài cho từng dạng câu hỏi trong Reading và Listening để tối ưu hóa thời gian và độ chính xác."
            },
            "tasks": {
                "reading": [
                    "Tuần 1: Làm quen chiến thuật dạng bài True/False/Not Given; học cách tránh bẫy từ khóa gây nhiễu.",
                    "Tuần 2: Chinh phục dạng bài Matching Headings; luyện đọc nắm ý chính của đoạn văn (main idea) nhanh chóng.",
                    "Tuần 3: Luyện tập dạng bài Multiple Choice và Matching Information; tối ưu hóa tốc độ tìm thông tin.",
                    "Tuần 4: Giải 2 đề Reading hoàn chỉnh của Cambridge IELTS và sửa chi tiết lỗi sai vào sổ tay lỗi sai."
                ],
                "listening": [
                    "Tuần 1: Chinh phục dạng bài Multiple Choice (Trắc nghiệm); tập trung nghe hiểu ý chính thay vì chỉ bắt từ khóa.",
                    "Tuần 2: Luyện tập dạng bài Map Labeling (Bản đồ); ghi nhớ từ vựng chỉ phương hướng và khoảng cách.",
                    "Tuần 3: Nâng cao tốc độ phản xạ nghe ghi thông tin với Listening Section 2 và Section 3.",
                    "Tuần 4: Giải 2 đề Listening hoàn chỉnh dưới áp lực phòng thi thực tế."
                ],
                "writing": [
                    "Tuần 1: Nghiên cứu các dạng biểu đồ trong Writing Task 1 và cách chọn lọc thông tin nổi bật để viết.",
                    "Tuần 2: Học cách viết câu so sánh số liệu, tỷ lệ phần trăm và xu hướng tăng/giảm một cách đa dạng.",
                    "Tuần 3: Viết hoàn chỉnh các bài mô tả biểu đồ Line Graph và Bar Chart; tập trung vào sự mạch lạc.",
                    "Tuần 4: Luyện tập viết bài dạng Table và Pie Chart dưới 20 phút."
                ],
                "speaking": [
                    "Tuần 1: Học cách xây dựng dàn bài Speaking Part 2 trong 1 phút chuẩn bị bằng sơ đồ tư duy (mindmap).",
                    "Tuần 2: Thực hành nói liên tục 2 phút các chủ đề Describe a Person và Describe a Place phổ biến.",
                    "Tuần 3: Luyện tập các chủ đề Describe an Event và Describe an Object; học cách kéo dài câu trả lời bằng cốt truyện.",
                    "Tuần 4: Thực hành nói Part 2 trước gương hoặc thu âm để kiểm soát thời gian nói đúng 2 phút."
                ],
                "default": [
                    "Tuần 1: Học chiến thuật làm bài Reading dạng Gap-filling và True/False/Not Given.",
                    "Tuần 2: Học cách nghe bắt thông tin chính xác cho dạng bài Form Completion trong Listening.",
                    "Tuần 3: Luyện tập kỹ năng Skimming & Scanning dưới áp lực thời gian tăng dần.",
                    "Tuần 4: Giải trọn bộ đề thi Listening & Reading của đề thi Cambridge IELTS."
                ]
            }
        },
        3: {
            "focus": "Writing Task 1 & 2 chuyên sâu",
            "rationales": {
                "reading": "Phân tích các bài đọc mẫu học thuật để học cách viết lập luận và từ vựng chuyên ngành cho Writing.",
                "listening": "Luyện nghe các bài hội thoại học thuật (Section 3 & 4) để nắm bắt cấu trúc lập luận của người nói.",
                "writing": "Tập trung tối ưu hóa cấu trúc 4 đoạn cho Task 2 và cách triển khai luận điểm mạch lạc (Cohesion & Coherence).",
                "speaking": "Luyện tập liên kết các câu nói bằng các từ nối (linking words) tự nhiên trong Speaking Part 3.",
                "default": "Tập trung tối ưu hóa cấu trúc bài viết, cách triển khai lập luận logic và đa dạng hóa vốn từ vựng học thuật để nâng điểm tiêu chí Coherence và Lexical Resource."
            },
            "tasks": {
                "reading": [
                    "Tuần 1: Đọc các bài mẫu Writing đạt điểm cao để học cách tổ chức đoạn văn học thuật.",
                    "Tuần 2: Phân tích các bài báo học thuật để tích lũy các collocations và từ vựng nâng cao cho bài viết.",
                    "Tuần 3: Luyện kỹ năng đoán nghĩa từ mới từ ngữ cảnh để tăng tốc độ làm bài đọc.",
                    "Tuần 4: Thực hành giải đề Reading học thuật khó (Section 3) đạt độ chính xác trên 75%."
                ],
                "listening": [
                    "Tuần 1: Luyện nghe các bài giảng học thuật (Listening Section 4) về chủ đề Khoa học, Lịch sử.",
                    "Tuần 2: Tập trung ghi chú nhanh (note-taking) các ý chính và cấu trúc bài nói khi nghe audio.",
                    "Tuần 3: Luyện tập nghe hiểu các quan điểm trái chiều của nhiều người nói trong Section 3.",
                    "Tuần 4: Giải các đề Listening nâng cao; tập trung sửa lỗi sai do không kịp bắt nhịp bài nghe."
                ],
                "writing": [
                    "Tuần 1: Học cấu trúc chuẩn 4 đoạn của Writing Task 2; thực hành viết câu mở bài và kết bài ấn tượng.",
                    "Tuần 2: Luyện cách triển khai luận điểm trong thân bài theo cấu trúc P.E.E.L để đạt điểm lập luận logic.",
                    "Tuần 3: Chinh phục dạng bài Opinion và Discussion; tập trung thể hiện quan điểm nhất quán.",
                    "Tuần 4: Viết hoàn chỉnh 3 bài Task 2 theo các chủ đề nóng và gửi giáo viên/AI chấm điểm chi tiết."
                ],
                "speaking": [
                    "Tuần 1: Làm quen với cấu trúc trả lời Speaking Part 3 (đưa ý kiến, giải thích nguyên nhân, đưa ví dụ).",
                    "Tuần 2: Học cách trả lời các câu hỏi so sánh, dự đoán tương lai và đánh giá lợi ích/tác hại.",
                    "Tuần 3: Sử dụng các từ liên kết (linking words) nâng cao để bài nói có tính kết nối cao.",
                    "Tuần 4: Thực hành trả lời các câu hỏi Part 3 hóc búa một cách tự tin, mạch lạc trong 40-50 giây."
                ],
                "default": [
                    "Tuần 1: Học cấu trúc tổng quát của bài viết Writing Task 2 (mở bài, thân bài, kết bài).",
                    "Tuần 2: Luyện viết mở bài và tổng quan cho các dạng bài biểu đồ Task 1 trong 5 phút.",
                    "Tuần 3: Tập triển khai luận điểm thân bài Task 2 rõ ràng mạch lạc.",
                    "Tuần 4: Viết hoàn chỉnh 1 bài Task 1 và 1 bài Task 2 trong thời gian giới hạn 60 phút."
                ]
            }
        },
        4: {
            "focus": "Speaking + Mock Exam tổng hợp",
            "rationales": {
                "reading": "Tiếp tục duy trì luyện đọc các bài báo (The Economist, BBC) để nâng cấp từ vựng band cao.",
                "listening": "Luyện nghe các giọng tiếng Anh khác nhau (Anh, Mỹ, Úc) để tránh bị bất ngờ trong phòng thi.",
                "writing": "Luyện viết dưới áp lực thời gian và nâng cấp vốn từ đồng nghĩa (synonyms) để tránh lặp từ.",
                "speaking": "Luyện nói 3 phần thi Speaking liên tục với giáo viên hoặc AI; tập trung cải thiện tiêu chí Fluency (trôi chảy) và Coherence (mạch lạc).",
                "default": "Phát triển phản xạ nói trôi chảy, sửa lỗi ngập ngừng và rèn luyện tâm lý phòng thi thông qua các bài thi thử tổng hợp."
            },
            "tasks": {
                "reading": [
                    "Tuần 1: Luyện đọc các bài xã luận khoa học phức tạp và học cách phân tích các lập luận đa chiều.",
                    "Tuần 2: Nâng tốc độ đọc hiểu lên 15 phút/bài bằng cách hạn chế dịch thầm từng từ trong đầu.",
                    "Tuần 3: Tập trung luyện giải các dạng bài Matching Information khó của bài đọc số 3.",
                    "Tuần 4: Thực hiện 3 bài kiểm tra Reading full dưới áp lực thời gian thực tế."
                ],
                "listening": [
                    "Tuần 1: Luyện nghe các nguồn tiếng Anh đa dạng giọng nói (Anh-Anh, Anh-Mỹ, Anh-Úc).",
                    "Tuần 2: Tập trung nghe các bài phỏng vấn học thuật dài; duy trì sự tập trung tối đa.",
                    "Tuần 3: Làm bài kiểm tra nghe dưới tốc độ audio tăng x1.1 để tăng độ nhạy bén phản xạ.",
                    "Tuần 4: Giải 3 bài kiểm tra Listening full và tự rà soát kỹ các câu trả lời sai."
                ],
                "writing": [
                    "Tuần 1: Luyện viết 2 bài Task 1 nâng cao (dạng Process hoặc Map) trong đúng 20 phút.",
                    "Tuần 2: Luyện viết Task 2 với thời gian giới hạn 35 phút; dành 5 phút lập dàn ý và 5 phút rà soát lỗi.",
                    "Tuần 3: Học cách sử dụng cấu trúc đảo ngữ, câu điều kiện hỗn hợp để nâng điểm ngữ pháp.",
                    "Tuần 4: Viết hoàn chỉnh bài thi viết (Task 1 + Task 2) trong 60 phút liên tục."
                ],
                "speaking": [
                    "Tuần 1: Thực hành thi thử Speaking full 3 phần với đồng hồ bấm giờ; tập trung giữ tốc độ nói ổn định.",
                    "Tuần 2: Luyện nói trôi chảy các chủ đề lạ, khó của Part 2 bằng cách sử dụng các chiến thuật ứng biến.",
                    "Tuần 3: Ghi âm bài nói Speaking full và tự sửa lỗi ngữ pháp, lỗi phát âm âm đuôi (ending sounds).",
                    "Tuần 4: Tham gia ít nhất 2 buổi thi thử Speaking đối mặt trực tiếp với giáo viên hoặc AI."
                ],
                "default": [
                    "Tuần 1: Thực hành bài nói Speaking Part 2 liên tục 2 phút với các chủ đề ngẫu nhiên.",
                    "Tuần 2: Luyện trả lời phản xạ Speaking Part 3 không ngập ngừng quá 3 giây.",
                    "Tuần 3: Thực hiện bài thi thử Speaking full 3 phần để quen với nhịp phòng thi.",
                    "Tuần 4: Làm bài thi thử Full Mock Exam (3 kỹ năng) tại trung tâm để rèn luyện độ bền."
                ]
            }
        },
        5: {
            "focus": "Ôn tập toàn diện + Thi thử",
            "rationales": {
                "reading": "Xem lại sổ tay lỗi sai (error log) trong các bài đọc để tránh lặp lại lỗi cũ.",
                "listening": "Tập trung tối đa vào các phần hay bẫy (như đánh vần tên, số điện thoại, viết hoa).",
                "writing": "Tập trung sửa lỗi ngữ pháp nhỏ (mạo từ, số ít số nhiều) và rà soát thời gian làm bài viết.",
                "speaking": "Giữ tâm lý tự tin, duy trì giọng điệu tự nhiên và tương tác bằng mắt tốt với giám khảo.",
                "default": "Rà soát lại toàn bộ lỗi sai hay gặp, tinh chỉnh chiến thuật phòng thi và làm các bài thi thử chuẩn chỉnh để đạt điểm số tối đa."
            },
            "tasks": {
                "reading": [
                    "Tuần 1: Đọc lại toàn bộ sổ tay lỗi sai Reading tích lũy trong suốt quá trình học.",
                    "Tuần 2: Làm các đề thi thử Reading chọn lọc; duy trì phong độ làm bài ổn định.",
                    "Tuần 3: Ôn tập lại chiến thuật làm bài cho các dạng bài hay sai nhất.",
                    "Tuần 4: Thư giãn đầu óc, giữ tinh thần thoải mái trước ngày thi."
                ],
                "listening": [
                    "Tuần 1: Rà soát lỗi chính tả hay gặp (double consonants, viết hoa, số nhiều/số ít).",
                    "Tuần 2: Luyện nghe nhẹ nhàng 15-20 phút mỗi ngày bằng podcast tin tức để giữ phản xạ.",
                    "Tuần 3: Làm bài thi thử Listening chính thức để làm quen với tai nghe phòng thi.",
                    "Tuần 4: Thư giãn đầu óc trước ngày thi."
                ],
                "writing": [
                    "Tuần 1: Xem lại các bài viết đã được sửa; tập trung ghi nhớ các lỗi sai lặp đi lặp lại.",
                    "Tuần 2: Viết nhanh dàn ý cho 10 đề thi Writing Task 2 ngẫu nhiên để rèn phản xạ lập luận.",
                    "Tuần 3: Luyện viết 2 bài Task 2 trọn vẹn; chú trọng sự mạch lạc và từ vựng chính xác.",
                    "Tuần 4: Thư giãn đầu óc trước ngày thi."
                ],
                "speaking": [
                    "Tuần 1: Luyện nói tự nhiên trước gương, chú ý đến khẩu hình miệng, ngữ điệu và ngôn ngữ cơ thể.",
                    "Tuần 2: Ôn tập nhanh các chủ đề dự đoán trong quý để có phản xạ ý tưởng tốt.",
                    "Tuần 3: Tham gia 1 buổi thi thử Speaking cuối cùng để kiểm tra phong độ.",
                    "Tuần 4: Thư giãn đầu óc trước ngày thi."
                ],
                "default": [
                    "Tuần 1: Đọc lại sổ tay lỗi sai tổng hợp của tất cả các kỹ năng.",
                    "Tuần 2: Thực hiện 1 bài thi thử Full Mock Exam chuẩn phòng thi.",
                    "Tuần 3: Ôn tập từ vựng, cấu trúc ngữ pháp học thuật cốt lõi.",
                    "Tuần 4: Nghỉ ngơi hợp lý, chuẩn bị giấy tờ cần thiết và tâm lý vững vàng đi thi."
                ]
            }
        }
    }
    
    for i in range(min(months, 5)):
        progress = (i + 1) / months
        milestone_band = round((current_band + gap * progress) * 2) / 2
        milestone_band = min(milestone_band, target_band)
        
        phase_num = min(i + 1, 5)
        phase_info = phase_data[phase_num]
        
        # Get rationale based on weakest skill
        rationales = phase_info["rationales"]
        rationale = rationales.get(weakest_skill, rationales["default"])
        
        # Get tasks based on weakest skill
        tasks_dict = phase_info["tasks"]
        tasks = tasks_dict.get(weakest_skill, tasks_dict["default"])
        
        milestones.append(Milestone(
            month=i + 1,
            target_band=milestone_band,
            target_cefr=band_to_cefr(milestone_band),
            focus=phase_info["focus"],
            rationale=rationale,
            tasks=tasks
        ))
    
    return milestones


def _skill_vn(skill: str) -> str:
    """Convert skill name to Vietnamese"""
    mapping = {
        "reading": "Đọc",
        "listening": "Nghe",
        "writing": "Viết",
        "speaking": "Nói"
    }
    return mapping.get(skill, skill.capitalize())
