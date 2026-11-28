#ifndef GM_LLM_SUP_H
#define GM_LLM_SUP_H

/* Optional sandboxed native LLM process manager inside hostd.exe.
 * Configured via [llm] or [[llm]] in nvfwd.toml; no-op otherwise. */
int llm_sup_init(int argc, char **argv);
void llm_sup_fini(void);

#endif
