-- Query to create a table in supabase
create table documents (
  id serial primary key,
  title text not null,
  body text not null,
  embedding vector(384)
);

-- Query to get matching documents
create or replace function public.match_documents (
  query_embedding vector(384),
  match_threshold float,
  match_count int
)
returns table (
  id bigint,
  title text,
  body text,
  similarity float
)
language sql stable
as $$
  select
    vector_test.id,
    vector_test.title,
    vector_test.body,
    1 - (vector_test.embedding <=> query_embedding) as similarity
  from vector_test
  where 1 - (vector_test.embedding <=> query_embedding) > match_threshold
  order by (vector_test.embedding <=> query_embedding) asc
  limit match_count;
$$;