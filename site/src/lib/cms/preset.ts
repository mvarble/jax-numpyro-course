// The course's content model, for @mvarble/mesearch-cms.
//
// The markdown files stay exactly where they are in the repository, and the
// site's URLs mirror their paths: `unit-01-functions-in-functions-out/README.md`
// is the page `/unit-01-functions-in-functions-out/`, a folder's README.md is
// the folder's page, and the top README.md is the home page.
//
// - The README and `concept-map.md` at the top are the course's own pages.
// - A unit is a `unit-*/` folder; its README.md is the unit's page, which holds
//   its question, readings, problems and open questions.
// - Any other `unit-*/*.md` is a page of the unit.
//
// The code (`exercises/`, `tests/`), `work/` (my reports and notes) and `site/`
// are not content. A link to any of them is rewritten to the file on GitHub.
import path from 'node:path';
import {
    docRecord,
    fileLinks,
    firstHeading,
    numberDocument,
    pageLinks,
    equations,
    parseHeadings,
    type Doctype,
    type Preset,
    type Resolver,
    type Store,
} from '@mvarble/mesearch-cms';

import type { CourseSnapshot, Page, PageKind, Unit } from './types.ts';

export interface CoursePresetOptions {
    // The repository's own directory, absolute.
    repoDir: string;
    // Where the repository lives on GitHub, for links to files not on the site.
    repoUrl: string;
    // SvelteKit's `paths.base`: empty, or a path starting with a slash.
    base?: string;
    // The runtime module that turns the snapshot into queries, absolute.
    runtime: string;
}

// The cms only reads content from a subdirectory of its root, and this
// course's content is the repository itself. So the root is the folder the
// repository sits in, and the content directory is the repository's own name.
export function cmsRoot(repoDir: string) {
    return path.dirname(path.resolve(repoDir));
}

export function coursePreset(options: CoursePresetOptions): Preset {
    const contentDir = path.basename(path.resolve(options.repoDir));
    const prefix = `${contentDir}/`;
    const rel = (id: string) => (id.startsWith(prefix) ? id.slice(prefix.length) : id);
    const links = fileLinks({
        contentDir,
        base: options.base ?? '',
        folderNames: ['README', 'index'],
        homeNames: ['README'],
    });

    // What kind of page a file is, from its path within the repository.
    function classify(id: string): { kind: PageKind; unit?: string } | undefined {
        const r = rel(id);
        if (r == 'README.md') return { kind: 'home' };
        if (r == 'concept-map.md') return { kind: 'map' };
        let m = /^(unit-[^/]+)\/README\.md$/.exec(r);
        if (m) return { kind: 'unit', unit: m[1] };
        m = /^(unit-[^/]+)\/[^/]+\.md$/.exec(r);
        if (m) return { kind: 'extra', unit: m[1] };
        return undefined;
    }

    const pathnameOf = (id: string) =>
        rel(id)
            .replace(/(^|\/)README\.md$/, '')
            .replace(/\.md$/, '');

    const page: Doctype = {
        name: 'course-page',
        claims: (file) => classify(file.id) !== undefined,
        initialize(store, file) {
            const { kind, unit } = classify(file.id)!;
            const pathname = pathnameOf(file.id);
            const title = firstHeading(file) ?? path.posix.basename(pathname);
            const headings = parseHeadings(file, { depth: 3 });
            // A page's own `katex_macros` frontmatter layers over the site's macros.
            const fm = file.frontmatter.katex_macros;
            const macros = fm && typeof fm == 'object' ? (fm as Record<string, string>) : {};
            store.addDoc(docRecord(file.id, kind, { headings, macros }));
            store.addPage({ pathname, doc: file.id, formats: { title, full: title } });
            // Numbered display equations, `$$ ... @tag(x) $$`, cited as `[](eq:x)`.
            numberDocument(store, file, { page: pathname, isComponent: () => false });
            const record: Page = {
                pathname,
                file: file.id,
                source: rel(file.id),
                kind,
                unit,
                title,
                shortTitle: title.replace(/^Unit \d+: /, ''),
                summary: summaryOf(store, file.id),
            };
            store.collection<Page>('pages').set(pathname, record);
        },
        finalize(store) {
            const pages = [...store.collection<Page>('pages').values()].sort((a, b) =>
                a.pathname.localeCompare(b.pathname),
            );
            const units = store.collection<Unit>('units');
            for (const unitPage of pages.filter((p) => p.kind == 'unit')) {
                const slug = unitPage.unit!;
                units.set(slug, {
                    slug,
                    pathname: unitPage.pathname,
                    title: unitPage.title,
                    number: Number(/^unit-(\d+)/.exec(slug)?.[1] ?? 0),
                    extras: pages
                        .filter((p) => p.unit == slug && p.kind == 'extra')
                        .map((p) => p.pathname),
                });
            }
        },
    };

    // A link to anything of the repository that is not a page of the site (the
    // exercises, the tests, `work/`) goes to that file on GitHub.
    const repoFiles: Resolver<string> = {
        name: 'repository',
        matchLink(url, _store, doc) {
            if (/^[a-z][a-z0-9+.-]*:/i.test(url) || url.startsWith('#') || url.startsWith('/'))
                return undefined;
            const target = path.posix.normalize(
                path.posix.join(path.posix.dirname(rel(doc.id)), url.replace(/[?#].*$/, '')),
            );
            if (target.startsWith('..')) return undefined;
            const onSite =
                (/\.md$/.test(target) && classify(prefix + target) !== undefined) ||
                /^unit-[^/]+\/?$/.test(target) ||
                target == '.';
            return onSite ? undefined : url;
        },
        resolve(_store, doc, written) {
            const target = path.posix.normalize(
                path.posix.join(path.posix.dirname(rel(doc.id)), written),
            );
            const kind = written.endsWith('/') ? 'tree' : 'blob';
            return `${options.repoUrl}/${kind}/main/${target.replace(/\/$/, '')}`;
        },
        rewriteLink(node, url) {
            node.url = url;
        },
    };

    return {
        name: 'course',
        contentDir,
        include: (id) => {
            const r = rel(id);
            return (
                id.startsWith(prefix) &&
                r.endsWith('.md') &&
                classify(id) !== undefined
            );
        },
        doctypes: [page],
        resolvers: [
            repoFiles,
            equations({ url: (pathname, slug) => links.url(pathname, `#eq:${slug}`) }),
            pageLinks(links),
        ],
        headingDepth: 3,
        runtime: options.runtime,
        snapshot: (store): CourseSnapshot => ({
            repoUrl: options.repoUrl,
            pages: Object.fromEntries(store.collection<Page>('pages')),
            units: [...store.collection<Unit>('units').values()].sort((a, b) => a.number - b.number),
            headings: Object.fromEntries([...store.docs].map(([id, doc]) => [id, doc.headings])),
        }),
    };
}

// What a listing shows for a page: the first paragraph under its "The
// question" heading, which for a unit is its question; otherwise its first
// paragraph. Plain text, with math left as `$...$`, cut at a sentence boundary
// when it runs long.
function summaryOf(store: Store, id: string): string {
    type Node = { type: string; value?: string; children?: Node[] };
    const children = store.file(id).mdast.children as unknown as Node[];
    const textOf = (n: Node): string =>
        n.type == 'text' || n.type == 'inlineCode'
            ? (n.value ?? '')
            : n.type == 'inlineMath'
              ? `$${n.value}$`
              : (n.children ?? []).map(textOf).join('');
    const lead = ['The question']
        .map((title) => children.findIndex((n) => n.type == 'heading' && textOf(n).trim() == title))
        .find((index) => index >= 0);
    const question = lead ?? -1;
    const after = question >= 0 ? children.slice(question + 1) : children;
    const node = after.find((child) => child.type == 'paragraph');
    if (!node) return '';
    const text = textOf(node).replace(/\s+/g, ' ').trim();
    if (text.length <= 280) return text;
    const sentences = text.match(/[^.?!]+[.?!]+(\s|$)/g) ?? [text];
    let out = '';
    for (const sentence of sentences) {
        if (out && (out + sentence).length > 280) break;
        out += sentence;
    }
    return out.trim();
}
