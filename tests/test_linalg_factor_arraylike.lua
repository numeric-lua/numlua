--
-- Array-like inputs for tensorsolve/eigh/eigvalsh/cholesky/lu.
--

local numlua = require("numlua")

test("tensorsolve accepts tables", function()
  assert_tensor(numlua.linalg.tensorsolve(
    { { 2, 0 }, { 0, 4 } }, { 6, 8 }), { 3, 2 })
end)

test("eigh accepts a table", function()
  local values, vectors = numlua.linalg.eigh({ { 2, 0 }, { 0, 1 } })
  assert_tensor(values, { 1, 2 })
  assert_shape(vectors, { 2, 2 })
end)

test("eigvalsh accepts a table", function()
  assert_tensor(numlua.linalg.eigvalsh({ { 2, 0 }, { 0, 1 } }), { 1, 2 })
end)

test("cholesky accepts a table", function()
  assert_tensor(numlua.linalg.cholesky({ { 4, 0 }, { 0, 9 } }),
    { { 2, 0 }, { 0, 3 } })
end)

test("lu accepts a table", function()
  local p, l, u = numlua.linalg.lu({ { 1, 2 }, { 3, 4 } })
  assert_shape(p, { 2, 2 })
  assert_shape(l, { 2, 2 })
  assert_shape(u, { 2, 2 })
end)
