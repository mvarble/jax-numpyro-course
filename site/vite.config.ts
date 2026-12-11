// The course site: the repository's markdown, read in place by
// @mvarble/mesearch-cms, compiled by @mvarble/mesearch-markdown (KaTeX with the
// base macro table, scrollable display math, Shiki), and laid out with
// @mvarble/mesearch-ui. The same packages mesearch, mkdoc and the blog use.
import path from 'node:path';
import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { createCms } from '@mvarble/mesearch-cms';
import { markdownPreprocessors } from '@mvarble/mesearch-markdown';
import { defineConfig, type Plugin } from 'vite';

import katex from './katex.config.ts';
import { cmsRoot, coursePreset } from './src/lib/cms/preset.ts';
import { remarkDropTitle } from './src/lib/markdown.ts';

const site = import.meta.dirname;
const repo = path.dirname(site);
const base = (process.env.BASE_PATH ?? '') as '' | `/${string}`;
const repoUrl = 'https://github.com/mvarble/jax-numpyro-course';

const cms = createCms({
    root: cmsRoot(repo),
    preset: coursePreset({
        repoDir: repo,
        repoUrl,
        base,
        runtime: path.join(site, 'src/lib/cms/runtime.ts'),
    }),
    macros: katex.macros,
    virtualId: '$cms',
    reload: 'data',
});

const NOT_PREBUNDLED = [
    '@mvarble/mesearch-cms',
    '@mvarble/mesearch-markdown',
    '@mvarble/mesearch-ui',
    'svelte',
];

export default defineConfig({
    plugins: [
        ...(cms.vite() as unknown as Plugin[]),
        ...((await sveltekit({
            extensions: ['.svelte', '.md'],
            preprocess: markdownPreprocessors({
                // The page's title is shown by the header, so its `#` heading
                // is dropped from the body once the cms has anchored it.
                remarkPlugins: [cms.remark, remarkDropTitle],
                katex: { macros: cms.macrosFor, label: 'course', watch: !!process.env.WATCH },
                mathBox: { liftTags: true },
            }),
            compilerOptions: {
                // Runes for the site's own components; documents are left to
                // Svelte to detect.
                runes: ({ filename }: { filename?: string }) =>
                    filename && filename.startsWith(path.join(site, 'src')) ? true : undefined,
            },
            adapter: adapter({ strict: true, fallback: '404.html' }),
            paths: { base, relative: false },
            prerender: {
                entries: ['*'],
                handleHttpError: 'warn',
                handleMissingId: 'warn',
                handleUnseenRoutes: 'ignore',
            },
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
        } as any)) as unknown as Plugin[]),
    ],
    server: { fs: { allow: [repo] } },
    optimizeDeps: { exclude: NOT_PREBUNDLED },
    ssr: {
        noExternal: ['@mvarble/mesearch-ui'],
        optimizeDeps: { exclude: NOT_PREBUNDLED },
    },
    build: { chunkSizeWarningLimit: 2000 },
});
