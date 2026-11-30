"""Render one TenSyGrid certificate per recipient in a JSON roster."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unicodedata


PACKAGE_DIR = Path(__file__).resolve().parent
ROLES = {
    "attendee": ("Certificate of Attendance", "attended"),
    "organizer": ("Certificate of Organization", "organized"),
}
TEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
    "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&",
    "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
})


def required_text(fields, key):
    value = fields.get(key)
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{key} must contain non-empty, printable text")
    return unicodedata.normalize("NFC", value.strip())


def certificate_filename(name):
    decomposed = unicodedata.normalize("NFD", name.casefold())
    unaccented = "".join(char for char in decomposed
                        if not unicodedata.category(char).startswith("M"))
    stem = unicodedata.normalize("NFC", "_".join(unaccented.split()))
    filename = f"{stem}.pdf"
    if (not stem or re.search(r'[<>:"/\\|?*]', stem) or stem.endswith(".")
            or re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])",
                            stem.split(".")[0])
            or len(filename.encode("utf-8")) > 255):
        raise ValueError(f"Name cannot be used as a PDF filename: {name!r}")
    return filename


def load_roster(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("The roster must be a JSON object")
    entries = data.get("recipients")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Add at least one person to recipients")

    recipients = []
    seen = set()
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Recipient {index} must contain a name and a role")
        name = required_text(entry, "name")
        role = required_text(entry, "role").casefold()
        if role not in ROLES:
            raise ValueError(f"Role for {name} must be attendee or organizer")
        filename = certificate_filename(name)
        if filename in seen:
            raise ValueError(f"Duplicate PDF filename: {filename}")
        seen.add(filename)
        recipients.append((name, role, filename))
    return recipients


def render_certificate(work_dir, name, role):
    title, participation = ROLES[role]
    fields = {
        "CertificateName": name,
        "CertificateTitle": title,
        "CertificateParticipation": participation,
    }
    source = work_dir / "certificate.tex"
    definitions = [
        rf"\def\{key}{{{value.translate(TEX_ESCAPES)}}}"
        for key, value in fields.items()
    ]
    source.write_text(
        "\n".join([*definitions, r"\input{tensygrid-certificate.tex}", ""]),
        encoding="utf-8",
    )
    command = [
        "xelatex", "-no-shell-escape", "-interaction=nonstopmode",
        "-halt-on-error", f"-output-directory={work_dir}", str(source),
    ]
    # TikZ's remembered page positions are resolved on the second pass.
    for _ in range(2):
        result = subprocess.run(
            command, cwd=PACKAGE_DIR, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode:
            raise RuntimeError(f"XeLaTeX failed for {name}\n{result.stdout[-4000:]}")
        if "Missing character:" in result.stdout:
            missing = next(line for line in result.stdout.splitlines()
                           if "Missing character:" in line)
            raise RuntimeError(f"The certificate font could not render {name}: {missing}")
    return work_dir / "certificate.pdf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="UTF-8 JSON file with names and roles")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_DIR / "certificates")
    args = parser.parse_args()

    try:
        recipients = load_roster(args.roster)
        if args.output_dir.exists():
            existing_names = {unicodedata.normalize("NFC", path.name).casefold()
                              for path in args.output_dir.iterdir()}
            for name, _, filename in recipients:
                if filename in existing_names:
                    raise FileExistsError(f"Certificate already exists for {name}")

        with TemporaryDirectory(prefix="tensygrid-certificates-") as temp_dir:
            rendered = []
            for index, (name, role, filename) in enumerate(recipients, start=1):
                work_dir = Path(temp_dir) / str(index)
                work_dir.mkdir()
                pdf = render_certificate(work_dir, name, role)
                rendered.append((pdf, args.output_dir / filename))

            args.output_dir.mkdir(parents=True, exist_ok=True)
            for pdf, destination in rendered:
                with pdf.open("rb") as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output)
        print(f"Created {len(recipients)} individual PDFs in {args.output_dir}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
