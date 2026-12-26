import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import markdoc from '@astrojs/markdoc';
import llmsTxt from 'starlight-llms-txt';
import me from './site.json' with { type: 'json' };

const person = { '@context': 'https://schema.org', '@type': 'Person', name: me.author, description: me.positioning, sameAs: [me.github, ...(me.links ?? []).map((l) => l.href)] };

export default defineConfig({
  site: me.url,
  base: process.env.BASE_PATH || '/',
  integrations: [
    starlight({
      title: me.title,
      description: me.positioning,
      social: [{ icon: 'github', label: 'GitHub', href: me.github }, ...(me.links ?? [])],
      head: [{ tag: 'script', attrs: { type: 'application/ld+json' }, content: JSON.stringify(person) }],
      sidebar: me.sidebar,
      customCss: ['./src/styles/theme.css'],
      plugins: [llmsTxt()],
      expressiveCode: { defaultProps: { wrap: true } },
    }),
    markdoc(),
  ],
});
