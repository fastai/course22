# Работа с курсом «Practical Deep Learning for Coders» через Codespaces


Чтобы начать, создайте codespace для этого репозитория, нажав сюда 👇 

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://github.com/codespaces/new?hide_repo_select=true&ref=master&repo=485606685)

Codespace откроется в веб-версии Visual Studio Code.

**Примечание**: Dev containers — это открытая спецификация, которую поддерживают [GitHub Codespaces](https://github.com/codespaces) и [другие совместимые инструменты](https://containers.dev/supporting).

## Открытие ноутбука

[Dev-контейнер](.devcontainer/devcontainer.json) полностью настроен и содержит всё необходимое ПО и [библиотеки машинного обучения](.devcontainer/requirements.txt) для этого курса.

В редакторе VS Code откройте любой файл ноутбука и начните выполнять ячейки ноутбука.

## Открытие codespace в JupyterLab

Вы можете открыть свой codespace в JupyterLab со страницы «Your codespaces» на [github.com/codespaces](https://github.com/codespaces) или с помощью [GitHub CLI](https://docs.github.com/en/codespaces/developing-in-codespaces/opening-an-existing-codespace?tool=cli#opening-an-existing-codespace) командой `gh codespace jupyter`. Подробнее см. в разделе «[Opening an existing codespace](https://docs.github.com/en/codespaces/developing-in-codespaces/opening-an-existing-codespace)».

## Codespaces с поддержкой GPU

Codespaces с поддержкой GPU теперь доступны в ограниченной бета-версии. Наличие доступа к GPU внутри codespace позволяет разработчикам запускать сложные модели машинного обучения намного быстрее. 

Чтобы запросить доступ к типам машин с GPU или к любому другому типу машин, [пожалуйста, заполните форму регистрации](https://github.surveymonkey.com/r/Y75GX9T).

После того как GPU будет включён и настроен для вашего codespace, раскомментируйте [этот раздел](.devcontainer/devcontainer.json#L9-L13), который устанавливает NVIDIA CUDA.

**Примечание**: Ноутбукам [09-small-models-road-to-the-top-part-2](09-small-models-road-to-the-top-part-2.ipynb) и [10-scaling-up-road-to-the-top-part-3](10-scaling-up-road-to-the-top-part-3.ipynb) требуется мощная машина, чтобы ядро не аварийно завершалось. Поэтому некоторые ячейки в этих двух ноутбуках могут не выполняться без codespace с поддержкой GPU.