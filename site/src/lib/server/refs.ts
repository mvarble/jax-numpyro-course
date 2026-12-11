// Pages as the components want them: links with their URLs worked out and
// their titles and summaries as HTML, with any math rendered.
import { base } from '$app/paths';
import { inlineHtml } from '@mvarble/mesearch-ui/server';
import { plain } from '@mvarble/mesearch-ui';
import type { OutlineEntry } from '@mvarble/mesearch-cms/runtime';

import katex from '../../../katex.config.ts';
import type { Page } from '$lib/cms/types';

export const href = (pathname: string) => `${base}/${pathname ? pathname + '/' : ''}`;

const html = (text: string) => inlineHtml(text, katex.macros);

export interface Link {
    key: string;
    kind: string;
    url: string;
    title: string;
    titleHtml: string;
    summaryHtml?: string;
    label?: string;
}

export const toLink = (page: Page, options: { short?: boolean; label?: string } = {}): Link => {
    const title = options.short ? page.shortTitle : page.title;
    return {
        key: page.pathname,
        kind: page.kind,
        url: href(page.pathname),
        title: plain(title),
        titleHtml: html(title),
        summaryHtml: page.summary ? html(page.summary) : undefined,
        label: options.label,
    };
};

export interface TocEntry {
    slug: string;
    depth: number;
    titleHtml: string;
    children: TocEntry[];
}

export const toToc = (entry: OutlineEntry): TocEntry => ({
    slug: entry.slug,
    depth: entry.depth,
    titleHtml: html(entry.title),
    children: entry.children.map(toToc),
});

export { html as inlineHtml };
