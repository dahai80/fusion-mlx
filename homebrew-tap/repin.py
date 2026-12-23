import os
import re
import sys


def set_url_sha(path, url, sha):
    # Repin a `url`/`sha256` pair. Prefers an exact URL match (release
    # tarball). Falls back to matching on the wheel filename so a synthetic
    # template URL (packages/py3/m/mlx/...) is replaced by the real PyPI
    # hashed-path URL together with its sha256 (v0.10.97 publish failure).
    s = open(path).read()
    pat = re.compile(r'(url "' + re.escape(url) + r'"\n\s*sha256 ")[0-9a-f]{64}')
    s2, n = pat.subn(lambda m: m.group(1) + sha, s)
    if n == 1:
        open(path, "w").write(s2)
        return "url"
    filename = os.path.basename(url)
    pat = re.compile(
        r'(url ")[^"\n]*' + re.escape(filename) + r'("\n\s*sha256 ")[0-9a-f]{64}'
    )
    s2, n = pat.subn(lambda m: m.group(1) + url + m.group(2) + sha, s)
    if n != 1:
        raise RuntimeError(f"expected exactly 1 sha256 after url {url}, found {n}")
    open(path, "w").write(s2)
    return "filename"


def set_resource_sha(path, name, sha):
    s = open(path).read()
    pat = re.compile(
        r'(resource "'
        + re.escape(name)
        + r'" do(?:(?!resource ")[\s\S])*?sha256 ")[0-9a-f]{64}'
    )
    s2, n = pat.subn(lambda m: m.group(1) + sha, s)
    if n != 1:
        raise RuntimeError(f"expected exactly 1 sha256 in resource {name}, found {n}")
    open(path, "w").write(s2)


if __name__ == "__main__":
    mode, path, key, sha = sys.argv[1:5]
    if mode == "url":
        print(set_url_sha(path, key, sha))
    else:
        set_resource_sha(path, key, sha)
