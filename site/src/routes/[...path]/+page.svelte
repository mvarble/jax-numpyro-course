<script lang="ts">
    import { Article, ArticleHeader, Pager, Parts, SequenceTrack, Toc, plain } from '@mvarble/mesearch-ui';

    let { data } = $props();
</script>

<svelte:head>
    <title>{data.title} · JAX and NumPyro</title>
    {#if data.summary}<meta name="description" content={plain(data.summary)} />{/if}
</svelte:head>

{#snippet header()}
    <ArticleHeader crumbs={data.crumbs} titleHtml={data.titleHtml} />
{/snippet}

{#snippet track()}
    {#if data.track}
        <SequenceTrack
            title={data.track.title}
            url={data.track.url}
            items={data.track.items}
            current={data.track.current}
            eyebrow={data.track.label}
        />
    {/if}
{/snippet}

{#snippet contents(folded: boolean)}
    <Toc entries={data.toc} label={folded ? 'Contents' : 'On this page'} />
{/snippet}

{#snippet after()}
    {#each data.lists as list (list.heading)}
        <section class="list">
            <h2>{list.heading}</h2>
            <Parts parts={list.parts} />
        </section>
    {/each}
{/snippet}

{#snippet footer()}
    {#if data.previous || data.next}
        <Pager label="Through the course" previous={data.previous} next={data.next} />
    {/if}
    <p class="source"><a href={data.source}>This page's source on GitHub</a></p>
{/snippet}

<Article
    kind={data.kind}
    {header}
    {after}
    {footer}
    left={data.track ? track : undefined}
    leftLabel={data.track?.label}
    right={data.toc.length ? contents : undefined}
>
    {#snippet children()}
        <div class="course-page kind-{data.kind}">
            <data.Content />
        </div>
    {/snippet}
</Article>
