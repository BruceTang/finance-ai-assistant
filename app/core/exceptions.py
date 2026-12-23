
class AppException(Exception):
    """
    项目统一业务异常
    """

    def __init__(
        self,
        message: str,
        code: int = 500,
        status_code: int = 500 # HTTP 状态码
    ):
        self.message = message
        self.code = code
        self.status_code = status_code

        super().__init__(message)
