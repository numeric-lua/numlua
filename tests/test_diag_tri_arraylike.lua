--
-- Array-like inputs for tril/triu/diagonal/trace/compress.
--

local numlua = require("numlua")

test("tril accepts a table", function()
  assert_tensor(numlua.tril({ { 1, 2 }, { 3, 4 } }),
    { { 1, 0 }, { 3, 4 } })
end)

test("triu accepts a table", function()
  assert_tensor(numlua.triu({ { 1, 2 }, { 3, 4 } }),
    { { 1, 2 }, { 0, 4 } })
end)

test("diagonal accepts a table", function()
  assert_tensor(numlua.diagonal({ { 1, 2 }, { 3, 4 } }), { 1, 4 })
end)

test("trace accepts a table", function()
  assert_eq(numlua.trace({ { 1, 2 }, { 3, 4 } }):item(), 5)
end)

test("compress accepts a table input", function()
  assert_tensor(numlua.compress({ true, false, true }, { 10, 20, 30 }),
    { 10, 30 })
end)
