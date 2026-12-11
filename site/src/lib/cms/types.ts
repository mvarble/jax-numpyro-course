import type { Heading } from '@mvarble/mesearch-cms/runtime';

export type PageKind = 'home' | 'map' | 'unit' | 'extra';

// One markdown file of the course, as a page of the site.
export interface Page {
    // The page's path on the site, without slashes at either end; '' is home.
    pathname: string;
    // The cms's id for the file, and the file's path within the repository.
    file: string;
    source: string;
    kind: PageKind;
    // The unit folder it belongs to, such as `unit-01-functions-in-functions-out`.
    unit?: string;
    // The file's first heading, and the same without "Unit N: " in front.
    title: string;
    shortTitle: string;
    // The first paragraph under "The question", or the first paragraph, as
    // plain text with its math left as `$...$`.
    summary: string;
}

export interface Unit {
    slug: string;
    pathname: string;
    title: string;
    number: number;
    // Pathnames of the unit's other pages, in the order their file names sort.
    extras: string[];
}

export interface CourseSnapshot {
    repoUrl: string;
    pages: Record<string, Page>;
    units: Unit[];
    headings: Record<string, Heading[]>;
}
