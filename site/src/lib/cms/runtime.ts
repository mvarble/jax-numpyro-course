// The queries the routes call, over the snapshot the preset takes. This module
// is bundled into the server build, so it imports only from the cms runtime.
import { buildOutline } from '@mvarble/mesearch-cms/runtime';

import type { CourseSnapshot, Page, Unit } from './types.ts';

export function bind(snapshot: CourseSnapshot) {
    const pages = snapshot.pages;
    const units = new Map(snapshot.units.map((unit) => [unit.slug, unit]));

    return {
        repoUrl: snapshot.repoUrl,
        page: (pathname: string): Page | undefined => pages[pathname],
        pages: (): Page[] => Object.values(pages),
        units: (): Unit[] => snapshot.units,
        unit: (slug: string | undefined): Unit | undefined => (slug ? units.get(slug) : undefined),
        // The headings below the page's title, nested.
        outline: (file: string) =>
            buildOutline((snapshot.headings[file] ?? []).filter((heading) => heading.depth > 1)),
        headings: (file: string) =>
            (snapshot.headings[file] ?? []).filter((heading) => heading.depth > 1),
    };
}

export type CourseCms = ReturnType<typeof bind>;
