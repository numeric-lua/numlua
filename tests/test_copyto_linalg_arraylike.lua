--
-- Array-like inputs for copyto source/where and svd/qr/svdvals.
--

local numlua = require("numlua")

test("copyto accepts a table source", function()
  local destination = numlua.zeros(2)
  numlua.copyto(destination, { 1, 2 })
  assert_tensor(destination, { 1, 2 })
end)

test("copyto accepts a table where mask", function()
  local destination = numlua.zeros(2)
  numlua.copyto(destination, { 7, 8 }, { true, false })
  assert_tensor(destination, { 7, 0 })
end)

test("linalg.svd accepts a table", function()
  assert_shape(numlua.linalg.svd({ { 1, 0 }, { 0, 2 } }), { 2, 2 })
end)

test("linalg.qr accepts a table", function()
  assert_shape(numlua.linalg.qr({ { 1, 2 }, { 3, 4 } }), { 2, 2 })
end)

test("linalg.svdvals accepts a table", function()
  assert_tensor(numlua.linalg.svdvals({ { 1, 0 }, { 0, 2 } }), { 2, 1 })
end)
