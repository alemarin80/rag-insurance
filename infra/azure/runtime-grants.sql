-- Run as the schema owner with psql -v ON_ERROR_STOP=1 -v runtime_role=ROLE.
-- ROLE must already exist as a login with no elevated role memberships.
BEGIN;
GRANT USAGE ON SCHEMA public TO :"runtime_role";
GRANT SELECT ON public.chunks TO :"runtime_role";
GRANT SELECT, INSERT, UPDATE ON public.api_usage TO :"runtime_role";
GRANT INSERT ON public.user_feedback TO :"runtime_role";
GRANT USAGE ON SEQUENCE public.user_feedback_id_seq TO :"runtime_role";
COMMIT;
