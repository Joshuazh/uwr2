# Sphinx 文档国际化支持计划

## 背景

为 `docs/` 目录下的 Sphinx 文档配置国际化支持（中文）。

## 当前状态分析

1. `docs/source/conf.py` 文件中目前没有国际化相关的配置项
2. `docs/source/locales/` 目录不存在，需要创建

## 实施计划

```mermaid
graph TD
    A[检查当前配置] --> B[修改 conf.py 文件]
    B --> C[添加 language = 'en']
    B --> D[添加 locale_dirs = ['locales/']]
    B --> E[添加 gettext_compact = False]
    F[创建目录结构] --> G[创建 docs/source/locales/ 目录]
    H[验证配置] --> I[确认配置项已正确添加]
    H --> J[确认目录已创建]
    C --> H
    D --> H
    E --> H
    G --> H
```

### 详细步骤

1. **修改 `docs/source/conf.py` 文件**：
   - 在适当位置添加 `language = 'en'`（将英语设为源语言）
   - 添加 `locale_dirs = ['locales/']`（指定存放翻译文件的目录）
   - 添加 `gettext_compact = False`（使生成的 .pot 文件更易读）

2. **创建目录结构**：
   - 创建 `docs/source/locales/` 目录

### 实施后的效果

完成上述配置后，Sphinx 文档将具备国际化支持的基础设施：
- 源语言设置为英语
- 翻译文件将存放在 `docs/source/locales/` 目录中
- 生成的 .pot 文件将更易读

这样配置后，可以使用 Sphinx 的 `gettext` 构建器生成翻译模板，然后创建中文翻译文件，最终生成中文版本的文档。

conda run -n uwr_dev python -m sphinx -b html source build/html/en -D language='en'
conda run -n uwr_dev python -m sphinx -b html source build/html/zh -D language='zh'

## 后续步骤（不在当前任务范围内）

1. 使用 `sphinx-build -b gettext . _build/gettext` 命令生成翻译模板
2. 创建中文翻译目录 `locales/zh_CN/LC_MESSAGES/`
3. 复制并翻译 .pot 文件到 .po 文件
4. 编译 .po 文件为 .mo 文件
5. 构建中文文档