import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "homebrew-tap"))

from repin import set_resource_sha, set_url_sha

FORMULA = """class FusionMlx < Formula
  url "https://github.com/dahai80/fusion-mlx/releases/download/v0.10.97/fusion-mlx-v0.10.97.tar.gz"
  sha256 "1111111111111111111111111111111111111111111111111111111111111111"

  resource "mlx" do
        url "https://files.pythonhosted.org/packages/py3/m/mlx/mlx-0.32.0-cp312-cp312-macosx_14_0_arm64.whl"
        sha256 "2222222222222222222222222222222222222222222222222222222222222222"
  end

  resource "mlx-lm" do
        url "https://github.com/ml-explore/mlx-lm.git",
          commit: "ed1fca4c", tag: "ed1fca4c"
        sha256 "3333333333333333333333333333333333333333333333333333333333333333"
  end
end
"""


def _write(tmp_path):
    f = tmp_path / "fusion-mlx.rb"
    f.write_text(FORMULA)
    return f


SHA_A = "a" * 64
SHA_B = "b" * 64


def test_url_sha_repin_on_exact_url(tmp_path):
    f = _write(tmp_path)
    set_url_sha(
        str(f),
        "https://github.com/dahai80/fusion-mlx/releases/download/v0.10.97/fusion-mlx-v0.10.97.tar.gz",
        SHA_A,
    )
    text = f.read_text()
    assert SHA_A in text


def test_wheel_url_and_sha_repinned_keyed_on_filename(tmp_path):
    f = _write(tmp_path)
    real_url = "https://files.pythonhosted.org/packages/aa/a6/ab/mlx-0.32.0-cp312-cp312-macosx_14_0_arm64.whl"
    set_url_sha(str(f), real_url, SHA_A)
    text = f.read_text()
    assert real_url in text
    assert SHA_A in text
    assert "packages/py3/m/mlx/" not in text


def test_unknown_url_and_filename_errors(tmp_path):
    f = _write(tmp_path)
    try:
        set_url_sha(
            str(f), "https://files.pythonhosted.org/packages/xx/other-1.0.whl", SHA_A
        )
    except RuntimeError as e:
        assert "found 0" in str(e)
    else:
        raise AssertionError("expected error for unknown url")


def test_resource_sha_repin(tmp_path):
    f = _write(tmp_path)
    set_resource_sha(str(f), "mlx-lm", SHA_B)
    text = f.read_text()
    assert SHA_B in text
    assert "3333" not in text
