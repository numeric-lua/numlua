--
-- ravel_multi_index modes.
--

local numlua = require("numlua")

test("ravel_multi_index wrap wraps coordinates", function()
  local flat = numlua.ravel_multi_index({ { 3, 4 }, { 2, 3 } },
    { 2, 3 }, "C", "wrap")
  assert_tensor(flat, { 2, 6 })
end)

test("ravel_multi_index clip clamps coordinates", function()
  local flat = numlua.ravel_multi_index({ { 0, 4 }, { -2, 9 } },
    { 2, 3 }, "C", "clip")
  assert_tensor(flat, { 1, 6 })
end)

test("ravel_multi_index combines order F with wrap", function()
  local flat = numlua.ravel_multi_index({ { 3, 2 }, { 4, 3 } },
    { 2, 3 }, "F", "wrap")
  assert_tensor(flat, { 1, 6 })
end)

test("ravel_multi_index default mode remains raise", function()
  assert_error(function()
    numlua.ravel_multi_index({ { 3 }, { 1 } }, { 2, 3 })
  end, "out of range")
  assert_tensor(numlua.ravel_multi_index({ { 2 }, { 3 } }, { 2, 3 }),
    { 6 })
end)

test("ravel_multi_index validates mode", function()
  assert_error(function()
    numlua.ravel_multi_index({ { 1 }, { 1 } }, { 2, 3 }, "C", "bad")
  end, "mode")
end)
