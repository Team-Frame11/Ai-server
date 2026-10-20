"""세션 조회/소유권 오류.

검사지와 AI 면접을 하나의 session_id로 묶으면서, 다른 applicant_id가
남의 session_id를 사용하는 상황을 명시적으로 구분하기 위해 둔다.
"""


class SessionNotFoundError(ValueError):
    """요청한 session_id가 없거나 만료된 경우."""


class SessionOwnerMismatchError(ValueError):
    """session_id의 applicant_id와 요청의 applicant_id가 다른 경우."""
