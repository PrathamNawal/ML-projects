import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import markdoc from '@astrojs/markdoc';
import starlightBlog from 'starlight-blog';
import llmsTxt from 'starlight-llms-txt';

export default defineConfig({
  site: 'https://prathamnawal.github.io',
  base: process.env.BASE_PATH || '/',
  integrations: [
    starlight({
      title: 'Creator Momentum',
      plugins: [starlightBlog({ authors: { pratham: { name: 'Pratham Nawal' } } }), llmsTxt()],
      sidebar: [{ label: 'Docs', items: ['docs/how-it-works'] }],
    }),
    markdoc(),
  ],
});
