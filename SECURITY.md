# Security and privacy

RetainIQ is a local research/portfolio prototype, not a hardened multi-tenant service.

- The default workflow requires no API credentials or external AI service.
- Use non-confidential input only on shared or public deployments. CSV uploads and API requests are processed by the running Python service.
- Validate input schema and limits before scoring; do not upload untrusted serialized models.
- The release manifest checks artifact integrity, not repository publisher authenticity. Only execute code and load model artifacts from a trusted source.
- Optional local Ollama mode sends the user's question and a fixed evidence catalog to a configured localhost service. It does not send uploaded customer rows. Do not include personal or confidential information in questions.
- Authentication, secure hosting, quotas, audit logging, dependency auditing, and a reviewed production privacy policy would be required before processing actual private customer records in a deployed service.

Do not include personal information, credentials, or private customer files in issue reports.
