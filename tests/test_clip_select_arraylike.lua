--
-- Array-like inputs for clip/nan_to_num/select.
--

local numlua = require("numlua")

test("clip accepts a table", function()
  assert_tensor(numlua.clip({ -1, 0, 2 }, 0, 1), { 0, 0, 1 })
end)

test("nan_to_num accepts a table", function()
  assert_tensor(numlua.nan_to_num({ 0 / 0, 1 }), { 0, 1 })
end)

test("select accepts a condition table", function()
  assert_tensor(numlua.select({ { 1, 0 } }, { 5 }, 9), { 5, 9 })
end)

test("select accepts a choice table", function()
  assert_tensor(numlua.select({ true }, { { 1, 2 } }), { 1, 2 })
end)

test("select accepts a default table", function()
  assert_tensor(numlua.select({ false }, { 1 }, { 7, 8 }), { 7, 8 })
end)
