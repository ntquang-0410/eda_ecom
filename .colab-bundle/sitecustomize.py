"""Ép Python ưu tiên IPv4 khi phân giải tên miền.

Chỉ áp dụng cho tiến trình colab CLI (wrapper đặt PYTHONPATH trỏ vào thư mục này).
Lý do: mạng có IPv6 global nhưng đường tới Google bị hỏng; requests không
fallback IPv4 nên bị treo ở getaddrinfo/kết nối.
"""
import socket

_orig_getaddrinfo = socket.getaddrinfo


def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if family in (0, socket.AF_UNSPEC):
        try:
            infos = _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
            if infos:
                return infos
        except socket.gaierror:
            pass
    return _orig_getaddrinfo(host, port, family, type, proto, flags)


socket.getaddrinfo = getaddrinfo
