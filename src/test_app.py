import unittest
from contextlib import closing
from http.client import HTTPConnection


class StreamlitSmokeTest(unittest.TestCase):
    def test_app_returns_http_200(self):
        with closing(HTTPConnection("127.0.0.1", 8000, timeout=5)) as connection:
            connection.request("GET", "/")
            with connection.getresponse() as response:
                self.assertEqual(response.status, 200)


if __name__ == "__main__":
    unittest.main()
