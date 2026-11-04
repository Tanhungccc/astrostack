"""Astrometry.net (nova.astrometry.net) online plate-solving client.

Wraps the public REST API. Requires an API key (AN_API_KEY env or argument).
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import time
from email.mime.multipart import MIMEMultipart
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener, install_opener, urlopen

try:
    import http.cookiejar as _cookiejar
except Exception:  # pragma: no cover
    import cookielib as _cookiejar


class MalformedResponse(Exception):
    pass


class RequestError(Exception):
    pass


class AstrometryNetClient:
    default_url = "https://nova.astrometry.net/api/"

    def __init__(self, apiurl: str = default_url):
        self.session = None
        self.apiurl = apiurl

    def get_url(self, service: str) -> str:
        return self.apiurl + service

    def send_request(self, service, args=None, file_args=None):
        if args is None:
            args = {}
        if self.session is not None:
            args = dict(args)
            args.update({"session": self.session})
        payload = json.dumps(args)
        url = self.get_url(service)
        if file_args is not None:
            import random
            boundary_key = "".join(random.choice("0123456789") for _ in range(19))
            boundary = "===============%s==" % boundary_key
            headers = {"Content-Type": 'multipart/form-data; boundary="%s"' % boundary}
            data_pre = (
                "--" + boundary + "\n"
                "Content-Type: text/plain\r\n"
                "MIME-Version: 1.0\r\n"
                "Content-disposition: form-data; name=\"request-json\"\r\n"
                "\r\n" + payload + "\n"
                "--" + boundary + "\n"
                "Content-Type: application/octet-stream\r\n"
                "MIME-Version: 1.0\r\n"
                "Content-disposition: form-data; name=\"file\"; filename=\"%s\"" % file_args[0]
                + "\r\n\r\n"
            )
            data_post = "\n--" + boundary + "--\n"
            data = data_pre.encode() + file_args[1] + data_post.encode()
        else:
            data = urlencode({"request-json": payload}).encode("utf-8")
            headers = {}
        request = Request(url=url, headers=headers, data=data)
        try:
            with urlopen(request) as f:
                txt = f.read()
            result = json.loads(txt)
            stat = result.get("status")
            if stat == "error":
                raise RequestError(result.get("errormessage", "(none)"))
            return result
        except HTTPError as e:
            raise RequestError(f"HTTP {e.code}: {e.reason}") from e

    def login(self, apikey: str) -> None:
        result = self.send_request("login", {"apikey": apikey})
        sess = result.get("session")
        if not sess:
            raise RequestError("no session in result")
        self.session = sess

    def upload(self, filename=None, data=None, **kwargs):
        args = dict(kwargs)
        file_args = None
        if filename is not None and data is None:
            with open(filename, "rb") as f:
                data = f.read()
        if data is not None:
            file_args = (filename or "image.fits", data)
        return self.send_request("upload", args, file_args)

    def job_status(self, job_id, justdict=False):
        result = self.send_request("jobs/%s" % job_id)
        if justdict:
            return result
        return result.get("status")

    def wait_for_job(self, job_id, poll=5.0, timeout=300.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            stat = self.job_status(job_id, justdict=True)
            st = stat.get("status", "")
            if st in ("success", "failure"):
                return stat
            time.sleep(poll)
        raise TimeoutError("astrometry.net job timed out")

    def get_wcs_url(self, job_id: int) -> str:
        return self.apiurl.replace("/api/", "/wcs_file/%i" % job_id)


def solve_image_online(image_path: str, apikey: str, timeout: float = 300.0):
    """Upload an image to astrometry.net and return the job status dict."""
    cookie_jar = _cookiejar.CookieJar()
    install_opener(build_opener(HTTPCookieProcessor(cookie_jar)))
    client = AstrometryNetClient()
    client.login(apikey)
    with open(image_path, "rb") as f:
        data = f.read()
    upres = client.upload(filename=image_path, data=data, allow_commercial_use="d",
                          allow_modifications="d", publicly_visible="n")
    if upres.get("status") != "success":
        raise RequestError(str(upres))
    sub_id = upres["subid"]
    # wait for job id
    t0 = time.time()
    job_id = None
    while time.time() - t0 < timeout:
        stat = client.send_request("submissions/%s" % sub_id)
        jobs = stat.get("jobs", [])
        for j in jobs:
            if j is not None:
                job_id = j
                break
        if job_id is not None:
            break
        time.sleep(5)
    if job_id is None:
        raise TimeoutError("no job id from submission")
    result = client.wait_for_job(job_id, timeout=timeout)
    return {"job_id": job_id, "status": result, "wcs_url": client.get_wcs_url(job_id)}


__all__ = ["AstrometryNetClient", "solve_image_online", "RequestError", "MalformedResponse"]
''