--
-- Array-like inputs for tile/repeat/resize/diag.
--

local numlua = require("numlua")

test("tile accepts a table", function()
  assert_shape(numlua.tile({ 1, 2 }, 2), { 4 })
end)

test("repeat accepts a table", function()
  assert_tensor(numlua.repeat_({ 1, 2 }, 2), { 1, 1, 2, 2 })
end)

test("resize accepts a table", function()
  assert_tensor(numlua.resize({ 1, 2, 3 }, { 4 }),
    { 1, 2, 3, 0 })
end)

test("diag accepts a table vector", function()
  assert_tensor(numlua.diag({ 1, 2 }),
    { { 1, 0 }, { 0, 2 } })
end)

test("diagflat accepts a table matrix", function()
  assert_tensor(numlua.diagflat({ { 1, 2 }, { 3, 4 } }),
    { { 1, 0, 0, 0 }, { 0, 2, 0, 0 }, { 0, 0, 3, 0 }, { 0, 0, 0, 4 } })
end)
