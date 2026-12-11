import { json } from '@sveltejs/kit';
import { cms } from '$cms';
import { plain } from '@mvarble/mesearch-ui';
import type { SearchEntry } from '@mvarble/mesearch-ui';

import { href, inlineHtml } from '$lib/server/refs';

export const prerender = true;

// What the search palette looks through: every page, with its headings.
export const GET = () =>
    json(
        cms.pages().map(
            (page): SearchEntry => ({
                key: page.pathname,
                kind: page.kind,
                url: href(page.pathname),
                title: plain(page.title),
                summary: plain(page.summary ?? ''),
                summaryHtml: page.summary ? inlineHtml(page.summary) : undefined,
                headings: cms.headings(page.file).map((h) => ({ title: plain(h.title), slug: h.slug })),
            }),
        ),
    );
