import { error } from '@sveltejs/kit';
import { cms } from '$cms';

import { href, inlineHtml, toLink, toToc, type Link } from '$lib/server/refs';
import type { Page } from '$lib/cms/types';

// Every page of the course.
export const entries = () => cms.pages().map((page) => ({ path: page.pathname }));

const pagesOf = (pathnames: string[]) =>
    pathnames.map((pathname) => cms.page(pathname)).filter((page): page is Page => !!page);

export const load = ({ params }) => {
    const pathname = params.path.replace(/\/+$/, '');
    const page = cms.page(pathname);
    if (!page) error(404, `There is no page at /${pathname}/.`);

    const unit = cms.unit(page.unit);
    const unitPage = unit ? cms.page(unit.pathname) : undefined;

    // The track down the left of a unit's pages: every unit so far, in order.
    const units = cms.units();
    const track = unit
        ? units.map((u) => {
              const p = cms.page(u.pathname)!;
              return {
                  key: p.pathname,
                  url: href(p.pathname),
                  titleHtml: inlineHtml(p.shortTitle),
                  label: String(u.number),
              };
          })
        : [];
    const index = page.kind == 'unit' ? track.findIndex((stop) => stop.key == page.pathname) : -1;

    const crumbs: Array<{ label: string; url?: string; note?: string }> = [];
    if (page.kind != 'home') crumbs.push({ label: 'Course', url: href('') });
    if (page.kind == 'unit' && index >= 0)
        crumbs.push({ label: 'Units', note: `${index + 1} of ${track.length}` });
    if (unitPage && page.kind != 'unit')
        crumbs.push({ label: unitPage.shortTitle, url: href(unitPage.pathname) });

    // What a page lists after its body: the units on the home page, and a
    // unit's other pages on the unit's.
    const lists: Array<{ heading: string; parts: Link[] }> = [];
    if (page.kind == 'home') {
        lists.push({
            heading: 'Units',
            parts: units.map((u) => toLink(cms.page(u.pathname)!, { label: String(u.number) })),
        });
    }
    if (page.kind == 'unit' && unit?.extras.length) {
        lists.push({ heading: 'Also in this unit', parts: pagesOf(unit.extras).map((p) => toLink(p)) });
    }

    return {
        filename: page.file,
        kind: page.kind,
        title: page.title,
        titleHtml: inlineHtml(page.title),
        summary: page.summary,
        crumbs,
        toc: cms.outline(page.file).map(toToc),
        track: track.length
            ? { title: 'JAX and NumPyro', url: href(''), items: track, current: unitPage!.pathname, label: 'Units' }
            : undefined,
        previous: index > 0 ? { url: track[index - 1]!.url, titleHtml: track[index - 1]!.titleHtml } : undefined,
        next:
            index >= 0 && index < track.length - 1
                ? { url: track[index + 1]!.url, titleHtml: track[index + 1]!.titleHtml }
                : undefined,
        lists,
        source: `${cms.repoUrl}/blob/main/${page.source}`,
    };
};
