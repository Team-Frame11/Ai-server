# services.assessment: 심리검사 도메인 (NEO/ANGER/PCLR/PREF).
# questionnaire: 문항 정의 + 답안 검증
# scoring_rules: 순수 채점 규칙 (LLM 없음)
# questionnaire_scoring: 검사 제출(채점+저장 -> assessment_id) 진입점
# assessment_store: 채점 결과 보관(Redis) 서비스 계층
# final_feedback: assessment_id -> 3개 검사(NEO/ANGER/PCLR) AI 최종 피드백 진입점
# personality_analysis: 검사 결과 LLM 성격 분석 (실패 시 규칙 fallback)
