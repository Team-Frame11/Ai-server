# services: 핵심 비즈니스 로직과 AI 모델 추론 연동을 담당하는 서비스 패키지.
# 데이터 저장소 접근은 repositories/에 위임한다.
#
# ── 서브패키지 ─────────────────────────────────────────────────────────
# services.llm:            LLM/AI 모델 인프라 (client, json_utils, context, image_classifier + assets) - 전 도메인 공유
# services.interview:      면접 흐름 (first_question, follow_up, session, feedback)
# services.assessment:     심리검사 (questionnaire, scoring_rules, personality_*, questionnaire_scoring)
# services.recommendation: PREF 기반 품종 추천 (preference_matching, breed_recommendation) - 이미지 분류 AI는 services.llm 담당
