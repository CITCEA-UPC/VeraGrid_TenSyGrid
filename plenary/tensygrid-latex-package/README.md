# TenSyGrid $\LaTeX$ Package (under development)
This package provides a style definition for typesetting documents in TenSyGrid design guidelines.

## Table of Contents
* [Support](#support)
* [Usage](#usage)
  * [Partner Acronyms](#partner-acronyms)
* [Attendance Certificates](#attendance-certificates)

## Support
The package currently only supports the following document classes:

+ [beamer (alpha state)](https://ctan.org/pkg/beamer) - LaTeX class for producing presentations and slides
+ [koma-script](https://ctan.org/pkg/koma-script) - A bundle of versatile classes and packages
  + [scrreprt (pre-alpha)](https://ctan.org/pkg/scrreprt) - Koma-Script "report" class
## Usage
This packages requires the `xelatex` $\LaTeX$ program that runs `xetex` $\TeX$ engine. This is because the regular `pdflatex` setup is not ideal for external font usage, i.e, the `Ralleway` font family for TenSyGrid.

### Partner Acronyms
The package contains predefined templates adapted to each TenSyGrid partner via an optional argument, e.g.,
```latex
\usepackage[IWES]{tensygrid}
```

A table with all the partner acronyms is given next:

| Acronym | Partner                                      |
|---------|----------------------------------------------|
| IWES    | Fraunhofer Institute for Wind Energy Systems |
| UPC     | Universitat Politècnica de Catalunya         |
| eRoots  | eRoots Analytics                             |
| HAW     | Hamburg University of Applied Sciences       |
| UM      | University of Malta                          |

## Attendance Certificates

Edit the event details in [tensygrid-certificate.tex](tensygrid-certificate.tex). The issue date follows the event date. The footer credits CITCEA-UPC and eRoots Analytics as co-organizers. The consortium support line shows the Fraunhofer IWES, HAW Hamburg, and University of Malta logos.

Create a local file named `certificate-recipients.json` beside the template. Enter one entry per person. Use `attendee` for a certificate of attendance or `organizer` for a certificate of organization. Enter accents and punctuation directly in UTF-8.

```json
{
  "recipients": [
    {"name": "Example Attendee", "role": "attendee"},
    {"name": "Example Organizer", "role": "organizer"}
  ]
}
```

With Python 3 and XeLaTeX installed, run this command from the package directory:

```sh
python3 generate_certificates.py certificate-recipients.json
```

The generator writes one PDF per person, for example `certificates/example_attendee.pdf`. Filenames use lowercase, omit accents, and replace spaces with underscores. The full name on the certificate retains its original spelling. The generator checks for duplicate filenames and existing files before rendering. To regenerate a certificate, move the previous PDF out of the output folder first.

Git ignores both `certificate-recipients.json` and the generated files in `certificates/`. Keep the local roster at that name when working inside the repository.
