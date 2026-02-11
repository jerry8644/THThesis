# **Notes of [[workflow]]**
## Flowchart

```mermaid
flowchart TD
    A[ChatGPT]
    B[state.md]
    B1[Next state]
    C[RA sanity]
    D[Archive]
    E[backlog]
    F[RA run]
    G[Results]

    A --> B
    B --> B1
    B --> C

    C -->|STOP| D
    C -->|OK| E

    E --> F
    F --> G
    G --> A

    C -.wait.- B1
```
