# How to Contribute

## Contributor License Agreement

Contributions to this project must be accompanied by a Contributor License
Agreement. You (or your employer) retain the copyright to your contribution,
this simply gives us permission to use and redistribute your contributions as
part of the project. Head over to <https://cla.developers.google.com/> to see
your current agreements on file or to sign a new one.

You generally only need to submit a CLA once, so if you've already submitted one
(even if it was for a different project), you probably don't need to do it
again.

## Code reviews

[AGENTS.md](AGENTS.md) describes the conventions every contributor should
follow.

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://help.github.com/articles/about-pull-requests/) for more
information on using pull requests.

## Running the tests

Install the test dependencies and run the suite under both 32-bit (default) and
64-bit JAX precision:

```sh
pip install -e ".[test]"
pytest tests
JAX_ENABLE_X64=1 pytest tests
```

## Generative AI Contributions

All submissions to Google Open Source projects need to follow Google’s
Contributor License Agreement (CLA), which covers any original work of
authorship included in the submission. This doesn’t prohibit the use of coding
assistance tools, including tool-, AI-, or machine-generated code, as long as
these submissions abide by the CLA's requirements.

## Community Guidelines

This project follows [Google's Open Source Community
Guidelines](https://opensource.google/conduct/).
