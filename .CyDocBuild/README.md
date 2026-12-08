# Documentation sources

The manual uses **CyDoc 0.2.0**, packaged from the official
[CyDoc source repository](https://github.com/MrMybal/CyDoc). Its local package archive is
kept in `vendor/` so that the documentation tool version does not depend on a sibling checkout
or an unrelated npm package. Node.js 22+ is required for generation.

From the repository root:

```sh
npm ci --prefix .CyDocBuild
npm run build --prefix .CyDocBuild
npm run check --prefix .CyDocBuild
```

Both build and check regenerate `Documentation/`. Edit `manual/en/` first, increment the
page revision when its meaning changes, then update the complete French translation and its
`sourceRevision`. Keep page IDs, parent IDs and explicit anchors identical across languages.
Do not edit generated bundles or manifests. The existing `docs/cynafr-format.md` remains a
compatible Markdown reference; update its content and both manual translations together.

Ship the complete `Documentation/` folder. Open `Documentation/Documentation.html` directly;
reading requires neither Node.js nor a server. Keep this authoring workspace, `node_modules/`
and internal records out of application packages. The separate generated `Documentation/DocAI.md`
is guidance for agents, outside the human reader's navigation and search.
