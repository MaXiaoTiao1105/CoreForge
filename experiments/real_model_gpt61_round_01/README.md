# gpt-6.1-sol 真实单轮调用 01

使用用户提供的 OpenAI-compatible endpoint 和新凭据，调用模型目录中的 `gpt-6.1-sol`，并把 Supervisor 的真实输出驱动到 ARM 侧 Planner/Coder/评测边界。

凭据只通过环境变量使用，未写入本目录或 Git。
