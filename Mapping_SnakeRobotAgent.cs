// Mapping_SnakeRobotAgent.cs (修正版)
// 必要な using を先頭に揃えています
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System;
using UnityEngine;
using UnityEngine.UI;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEngine.SceneManagement;
using Unity.VisualScripting;
using System.Linq;
using UnityEngine.Rendering; // AsyncGPUReadback
using Unity.Collections;    // NativeArray

[System.Serializable]
public class MappingAxleInfo
{
    public WheelCollider firstLeftWheel;
    public WheelCollider firstRightWheel;
    public WheelCollider secondLeftWheel;
    public WheelCollider secondRightWheel;
    public WheelCollider thirdLeftWheel;
    public WheelCollider thirdRightWheel;
}

public class Mapping_SnakeRobotAgent : Agent
{
    // -----------------------
    // Inspector-assigned
    // -----------------------
    public Camera agentCamera;             // マッピングに使うカメラ（Inspector）
    public GameObject Body1;// ロボット基準点（これをマップ中心にする）
    public GameObject Body2;
    public GameObject Body3;
    Rigidbody rBody1;
    Rigidbody rBody2;
    Rigidbody rBody3;
    public RawImage mapRawImage;           // 占有マップ表示 (UI)
    public RawImage depthDebugRawImage;    // ToF の深度デバッグ画像表示 (UI)
    public Material freeOverlayMaterial;   // optional: overlay materials
    public Material blockedOverlayMaterial;

    public int episodeCountAll = 0;
    int actionStepCount = 0;
    int collisionCountLog = 0;
    
    // -----------------------
    // ToF sensor parameters (実機に合わせる)
    // -----------------------
    [Header("ToF sensor (sim)")]
    public int tofWidth = 240;             // 実機 240
    public int tofHeight = 180;            // 実機 180
    public float tofMaxRange = 4.0f;       // 4m
    public float tofHorizontalFov = 69f;   // deg (製品仕様)
    public float tofVerticalFov = 51f;     // deg (製品仕様)
    public int sampleStep = 1;             // サブサンプリング: 1=全画素 2=2ピクセルごと (パフォーマンス)
    
    
    // -----------------------
    // Map parameters
    // -----------------------
    [Header("Map")]
    public float mapSizeMeters = 10.0f;    // 10m x 10m
    public float gridResolution = 0.1f;    // 0.1m per cell
    public bool followRobot = false;        // ロボット移動に合わせてマップをシフトして追従する
    public float mappingInterval = 0.2f;   // 秒ごとに更新 (例 0.2 = 5Hz)



    // -----------------------
    // Internal state
    // -----------------------
    private int gridWidth;
    private int gridHeight;
    private enum ExplorationState : byte { Unknown = 0, Free = 1, Blocked = 2 }
    private ExplorationState[,] explorationGrid;
    private int[,] blockedConfirmCounter;   // Blocked を確定するための連続ヒットカウンタ
    private int blockedConfirmThreshold = 2; // 2フレーム連続で Blocked 確定

    private Texture2D mapTexture;
    private Texture2D depthDebugTexture;

    // overlay meshes
    private Mesh freeMesh;
    private Mesh blockedMesh;
    private List<Vector3> freeVerts;
    private List<int> freeIndices;
    private List<Vector3> blockedVerts;
    private List<int> blockedIndices;

    // map origin (左下ワールド座標) — 内部的に管理
    private Vector3 mapOriginWorld; // left-bottom corner in world coords

    private float lastMapTime = 0f;

    // helper (cache)
    private Vector3 halfMapMeters;


    int actionCount = 10; // 行動の回数をカウント

    // episodeCount1とepisodeCount2は同じ値にすること
    public int episodeCount1; // 指定したエピソード回数をカウント（評価用）
    public int episodeCount2; // ゴール到達率の分母（評価用）
    int goalCountEval = 0; // ゴール到達回数をカウント（評価用）
    int[] collisionCount = new int[100]; // ゴール到達までに瓦礫に衝突した回数（1エピソードごとに算出）
    int fallCount = 0; // フィールドから落下した回数をカウント（評価用）
    int fallFlg = 0; // フィールドから落下（1なら落下0なら未落下）
    int timeUpFlg = 1; // 時間切れ（1なら時間切れ0なら時間内）

    bool evalFlg = true; // trueは未評価、falseは評価済み
    float episodeReward = 0.0f; // 1エピソードごとの獲得報酬を計測

    public List<MappingAxleInfo> MappingaxleInfos;
    public float maxMotorTorque = 100f;

    public Terrain terrain;
    public GameObject road;
    public event System.Action OnEndEpisode;
    public event System.Action OnStartEpisode;
    public float Robot_positionRandomRange = 0.1f;
    
    [Header("Map Classification")]
    public float hthreshold = 0.15f; // 例: 15cm

    [Header("Reward Parameters")]
    public float ExploreRewardCoefficient = 0.005f; // 新規探索セルあたりの報酬係数
    public float TimePenalty = -0.0001f;          // タイムステップあたりのペナルティ (効率性ペナルティ)

    // 内部状態 (Internal state) に追加
    private int totalMapCells;                      // マップ全体のセル総数
    private int newlyExploredCount = 0;             // 1マップ更新サイクルで新規に探索されたセル数
    private int exploredCellCount = 0;              // 累積の探索済みセル総数 (Free + Blocked)
    public Text ExplorationRateText; // 探索率を表示するためのTextコンポーネント (Inspectorで設定)
    
    [Header("Observation Parameters")]
    public int LocalMapRadius = 10; // ロボットの中心から前後左右5セルを観測 (全体で 11x11) 前後左右10=21x21=441
    [Header("Random Obstacles")]
    public bool useRandomObstacles = true; // チェックを入れると実行、外すと実行しない
    public GameObject[] wallGroups; // Wall1, Wall2, Wall3, Wall4, Wall5 をインスペクターでアサインしてください
    void Start()
    {
        agentCamera.targetTexture = null;

        agentCamera.depthTextureMode = DepthTextureMode.Depth;

        rBody1 = Body1.GetComponent<Rigidbody>();
        rBody2 = Body2.GetComponent<Rigidbody>();
        rBody3 = Body3.GetComponent<Rigidbody>();

        // safety checks
        if (agentCamera == null)
        {
            Debug.LogError("[Mapping] agentCamera not assigned.");
            enabled = false;
            return;
        }

         // camera FOV を実機に合わせる（Inspector でも可）
        agentCamera.fieldOfView = Mathf.Max(agentCamera.fieldOfView, tofVerticalFov); // vertical FOV in Unity is fieldOfView
        // note: if you need exact horizontal FOV control, use aspect ratio adjustments or change sensor calibration.

        // grid size
        gridWidth = Mathf.RoundToInt(mapSizeMeters / gridResolution);
        gridHeight = Mathf.RoundToInt(mapSizeMeters / gridResolution);

        if (gridWidth <= 0 || gridHeight <= 0)
        {
            Debug.LogError("[Mapping] invalid grid size.");
            enabled = false;
            return;
        }

        
        // allocate arrays
        explorationGrid = new ExplorationState[gridWidth, gridHeight];
        blockedConfirmCounter = new int[gridWidth, gridHeight];

        for (int x = 0; x < gridWidth; x++)
            for (int y = 0; y < gridHeight; y++)
            {
                explorationGrid[x, y] = ExplorationState.Unknown;
                blockedConfirmCounter[x, y] = 0;
            }

        // create map texture (one pixel = one grid cell)
        mapTexture = new Texture2D(gridWidth, gridHeight, TextureFormat.RGB24, false);
        mapTexture.filterMode = FilterMode.Point;
        if (mapRawImage != null) mapRawImage.texture = mapTexture;

        // create depth debug texture (ToF resolution)
        depthDebugTexture = new Texture2D(tofWidth, tofHeight, TextureFormat.RGB24, false);
        depthDebugTexture.filterMode = FilterMode.Point;
        if (depthDebugRawImage != null) depthDebugRawImage.texture = depthDebugTexture;

        // overlay
        SetupOverlayMeshes();

        Vector3 terrainCenter  = terrain.transform.position;
        // initial map origin: center on robot at start (robot as center)
        // mapOriginWorld = robotPos - halfMap
        halfMapMeters = new Vector3(mapSizeMeters * 0.5f, 0f, mapSizeMeters * 0.5f);
        // Vector3 robotPos = Body1.transform.position;
        // mapOriginWorld = new Vector3(robotPos.x - halfMapMeters.x, 0f, robotPos.z - halfMapMeters.z);

        // 【修正案】: マップ原点 (mapOriginWorld) をワールド座標 (-5.0, 0, -5.0) に固定
        halfMapMeters = new Vector3(0f, 0f, 0f);

        mapOriginWorld = new Vector3(terrainCenter.x, 0f, terrainCenter.z); // マップをTerrainに固定

        // initial visual update
        UpdateMapTexture();
        RebuildOverlayBuffersFromMap();
    }

    void SetupOverlayMeshes()
    {
        freeMesh = new Mesh();
        blockedMesh = new Mesh();
        freeVerts = new List<Vector3>(); freeIndices = new List<int>();
        blockedVerts = new List<Vector3>(); blockedIndices = new List<int>();

        var freeObj = GameObject.Find("ExplorationOverlay_Free");
        if (freeObj == null) freeObj = new GameObject("ExplorationOverlay_Free");
        var blockedObj = GameObject.Find("ExplorationOverlay_Blocked");
        if (blockedObj == null) blockedObj = new GameObject("ExplorationOverlay_Blocked");

        var fmf = freeObj.GetComponent<MeshFilter>(); if (fmf == null) fmf = freeObj.AddComponent<MeshFilter>();
        var fmr = freeObj.GetComponent<MeshRenderer>(); if (fmr == null) fmr = freeObj.AddComponent<MeshRenderer>();
        var bmf = blockedObj.GetComponent<MeshFilter>(); if (bmf == null) bmf = blockedObj.AddComponent<MeshFilter>();
        var bmr = blockedObj.GetComponent<MeshRenderer>(); if (bmr == null) bmr = blockedObj.AddComponent<MeshRenderer>();

        fmf.mesh = freeMesh;
        bmf.mesh = blockedMesh;
        if (freeOverlayMaterial != null) fmr.material = freeOverlayMaterial;
        if (blockedOverlayMaterial != null) bmr.material = blockedOverlayMaterial;

        fmr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        fmr.receiveShadows = false;
        bmr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        bmr.receiveShadows = false;
    }
    void Update()
    {
        if (Time.time - lastMapTime >= mappingInterval)
        {
            // optionally follow robot: shift internal grid if needed
            if (followRobot)
            {
                Vector3 robotPos = Body1.transform.position;
                Vector3 desiredOrigin = new Vector3(robotPos.x - halfMapMeters.x, 0f, robotPos.z - halfMapMeters.z);
                ShiftGridOriginIfNeeded(desiredOrigin);
            }

            // perform raycast-based ToF mapping
            RaycastDepthMapping();

            // update visuals
            UpdateMapTexture();
            RebuildOverlayBuffersFromMap();

            lastMapTime = Time.time;
        }
    }


    // -----------------------
    // Core: ToF 模擬 (Raycast ベース)
    // -----------------------
    private void RaycastDepthMapping()
    {

        // 【追記】新規探索カウントをリセット
        newlyExploredCount = 0;
        
        // precompute camera basis
        Transform camT = agentCamera.transform;
        Vector3 camPos = camT.position;

        // compute angular step for ToF pixel grid (we model sensor FOV)
        float hFovRad = tofHorizontalFov * Mathf.Deg2Rad;
        float vFovRad = tofVerticalFov * Mathf.Deg2Rad;

        // we iterate over simulated sensor pixels (u: horizontal, v: vertical)
        // uv in sensor space: u in [-0.5, 0.5], v in [-0.5,0.5] where center is 0
        // for each pixel compute direction vector in camera local space
        for (int v = 0; v < tofHeight; v += sampleStep)
        {
            float vNorm = (v + 0.5f) / (float)tofHeight - 0.5f;
            float vAngle = vNorm * vFovRad;

            for (int u = 0; u < tofWidth; u += sampleStep)
            {
                float uNorm = (u + 0.5f) / (float)tofWidth - 0.5f;
                float uAngle = uNorm * hFovRad;

                // construct direction in camera local coordinates
                // start with forward (Z), rotate by uAngle around Y and vAngle around X
                Vector3 dir = Quaternion.Euler(-vAngle * Mathf.Rad2Deg, uAngle * Mathf.Rad2Deg, 0f) * Vector3.forward;
                Vector3 worldDir = camT.rotation * dir;

                // cast ray
                if (Physics.Raycast(camPos, worldDir, out RaycastHit hit, tofMaxRange))
                {
                    // hit -> mark free along ray up to hit (sample a few points)
                    MarkFreeAlongRay(camPos, hit.point);

                    // mark blocked candidate (with confirmation)
                    MarkBlockedCandidate(hit.point);

                    // set depth debug pixel to scaled intensity
                    SetDepthDebugPixel(u, v, hit.distance);
                }
                else
                {
                    // no hit -> mark free up to max range
                    Vector3 farPoint = camPos + worldDir * tofMaxRange;
                    MarkFreeAlongRay(camPos, farPoint);

                    // depth debug: mark as far (black)
                    SetDepthDebugPixel(u, v, Mathf.Infinity);
                }
            }
        }

        // after filling depth debug pixels, apply
        if (depthDebugTexture != null) depthDebugTexture.Apply();
    }

    // mark several points along ray between start and end as Free
    private void MarkFreeAlongRay(Vector3 start, Vector3 end)
    {
        float dist = Vector3.Distance(start, end);
        int samples = Mathf.Max(1, Mathf.RoundToInt(dist / gridResolution)); // at least one sample per cell length
        // clamp samples for performance
        samples = Mathf.Clamp(samples, 1, 8);

        for (int s = 0; s <= samples; s++)
        {
            float t = s / (float)samples;
            Vector3 p = Vector3.Lerp(start, end, t);
            // small offset for free to avoid marking the obstacle point itself free
            if (s == samples) continue;
            MarkWorldPointFree(p);
        }
    }

    // mark candidate blocked (requires confirmation)
    private void MarkBlockedCandidate(Vector3 worldPos)
    {
        // [重要] 高さが閾値未満（Free空間）であるかを確認
        if (worldPos.y < hthreshold) return; // 高すぎる場合は、Freeとしてマークしない
    
        if (TryWorldToGrid(worldPos, out int gx, out int gz))
        {
            // do not allow immediate overwrite of Free by Blocked
            if (explorationGrid[gx, gz] == ExplorationState.Free)
            {
                // observed free previously -> do not immediately set blocked, optionally reset counter
                blockedConfirmCounter[gx, gz] = 0;
                return;
            }
            
            // 状態が変わる前の状態を記録 (Unknownかどうか)
            bool wasUnknown = (explorationGrid[gx, gz] == ExplorationState.Unknown);
            
            // increment confirm counter
            blockedConfirmCounter[gx, gz]++;

            if (blockedConfirmCounter[gx, gz] >= blockedConfirmThreshold)
            {
                if (wasUnknown) 
                {
                    // UnknownからBlockedに変わる場合にのみ、新規探索としてカウント
                    newlyExploredCount++;
                }

                explorationGrid[gx, gz] = ExplorationState.Blocked;
            }
        }
    }

        private void MarkWorldPointFree(Vector3 worldPos)
    {
        if (TryWorldToGrid(worldPos, out int gx, out int gz))
        {
            // only set Free if currently Unknown; do NOT overwrite Blocked
            if (explorationGrid[gx, gz] == ExplorationState.Unknown)
            {
                explorationGrid[gx, gz] = ExplorationState.Free;
                blockedConfirmCounter[gx, gz] = 0;

                // 【修正/追記】UnknownからFreeに変わったので新規探索としてカウント
                newlyExploredCount++; 
            }
            // if previously Blocked, do not overwrite (protect map)
        }
    }

        // -----------------------
    // Utilities: world <-> grid
    // -----------------------
    private bool TryWorldToGrid(Vector3 worldPos, out int gx, out int gz)
    {
        // project onto y=0 plane (map plane)
        float wx = worldPos.x;
        float wz = worldPos.z;

        gx = Mathf.FloorToInt((wx - mapOriginWorld.x) / gridResolution);
        gz = Mathf.FloorToInt((wz - mapOriginWorld.z) / gridResolution);

        if (gx < 0 || gx >= gridWidth || gz < 0 || gz >= gridHeight) return false;
        return true;
    }

    // shift mapOriginWorld and roll grid contents so map follows robot smoothly
    private void ShiftGridOriginIfNeeded(Vector3 desiredOrigin)
    {
        // compute delta in world coords
        Vector3 delta = desiredOrigin - mapOriginWorld;

        int shiftX = Mathf.RoundToInt(delta.x / gridResolution);
        int shiftZ = Mathf.RoundToInt(delta.z / gridResolution);

        if (shiftX == 0 && shiftZ == 0) return;

        // create new arrays and copy
        ExplorationState[,] newGrid = new ExplorationState[gridWidth, gridHeight];
        int[,] newCounter = new int[gridWidth, gridHeight];

        // initialize with Unknown / 0
        for (int x = 0; x < gridWidth; x++)
            for (int z = 0; z < gridHeight; z++)
            {
                newGrid[x, z] = ExplorationState.Unknown;
                newCounter[x, z] = 0;
            }

        for (int x = 0; x < gridWidth; x++)
        {
            for (int z = 0; z < gridHeight; z++)
            {
                int srcX = x + shiftX;
                int srcZ = z + shiftZ;
                if (srcX >= 0 && srcX < gridWidth && srcZ >= 0 && srcZ < gridHeight)
                {
                    newGrid[x, z] = explorationGrid[srcX, srcZ];
                    newCounter[x, z] = blockedConfirmCounter[srcX, srcZ];
                }
            }
        }

        explorationGrid = newGrid;
        blockedConfirmCounter = newCounter;

        // apply origin shift
        //mapOriginWorld = desiredOrigin;

        // ---------------------------------------------------------------------------------
        // 【修正後】実際にシフトした距離 (メートル単位) だけ原点を更新する
        // ---------------------------------------------------------------------------------

        // 実際にシフトしたメートル単位の距離を計算
        float actualShiftX = shiftX * gridResolution;
        float actualShiftZ = shiftZ * gridResolution;

        // 既存の原点に実際のシフト量を加算して、新しい原点を設定
        mapOriginWorld.x += actualShiftX;
        mapOriginWorld.z += actualShiftZ; 

        // 注意: Y座標は0のまま保持
    }

    
    // -----------------------
    // Visualization
    // -----------------------
    private void UpdateMapTexture()
    {
        if (mapTexture == null) return;

        for (int y = 0; y < gridHeight; y++)
        {
            for (int x = 0; x < gridWidth; x++)
            {
                Color c;
                switch (explorationGrid[x, y])
                {
                    case ExplorationState.Free: c = Color.white; break;
                    case ExplorationState.Blocked: c = Color.red; break;
                    default: c = Color.black; break;
                }
                mapTexture.SetPixel(x, y, c);
            }
        }

        mapTexture.Apply();
        if (mapRawImage != null) mapRawImage.texture = mapTexture;

            float currentRate = CalculateExplorationRate(); 

        if (ExplorationRateText != null)
        {
            // 小数点第2位まで表示 (例: Exploration Rate: 12.34%)
            ExplorationRateText.text = $"Exploration Rate: {currentRate:F2}%";

            // 必要であれば、セル数も表示する
            ExplorationRateText.text = $"Exploration Rate: {currentRate:F2}% ({exploredCellCount} / {totalMapCells})";
        }
    }

    private void RebuildOverlayBuffersFromMap()
    {
        freeVerts.Clear(); freeIndices.Clear();
        blockedVerts.Clear(); blockedIndices.Clear();

        for (int gx = 0; gx < gridWidth; gx++)
        {
            for (int gz = 0; gz < gridHeight; gz++)
            {
                Vector3 bottomLeft = new Vector3(
                    mapOriginWorld.x + gx * gridResolution,
                    0.01f,
                    mapOriginWorld.z + gz * gridResolution
                );

                if (explorationGrid[gx, gz] == ExplorationState.Free)
                    AddQuadToMesh(freeVerts, freeIndices, bottomLeft, gridResolution);
                else if (explorationGrid[gx, gz] == ExplorationState.Blocked)
                    AddQuadToMesh(blockedVerts, blockedIndices, bottomLeft, gridResolution);
            }
        }

        freeMesh.Clear();
        freeMesh.SetVertices(freeVerts);
        freeMesh.SetTriangles(freeIndices, 0);
        freeMesh.RecalculateNormals();

        blockedMesh.Clear();
        blockedMesh.SetVertices(blockedVerts);
        blockedMesh.SetTriangles(blockedIndices, 0);
        blockedMesh.RecalculateNormals();
    }

        private int AddQuadToMesh(List<Vector3> verts, List<int> indices, Vector3 pos, float r)
    {
        int i = verts.Count;
        float y = pos.y;
        verts.Add(new Vector3(pos.x, y, pos.z));
        verts.Add(new Vector3(pos.x, y, pos.z + r));
        verts.Add(new Vector3(pos.x + r, y, pos.z + r));
        verts.Add(new Vector3(pos.x + r, y, pos.z));
        indices.Add(i); indices.Add(i + 1); indices.Add(i + 2);
        indices.Add(i); indices.Add(i + 2); indices.Add(i + 3);
        return i;
    }

    // -----------------------
    // Depth Debug helper
    // -----------------------
    private void SetDepthDebugPixel(int u, int v, float distance)
    {
        if (depthDebugTexture == null) return;

        Color col;
        if (float.IsInfinity(distance) || distance <= 0f)
        {
            col = Color.black;
        }
        else
        {
            float norm = Mathf.Clamp01(distance / tofMaxRange); // 0..1
            // nearer -> brighter
            col = new Color(1f - norm, 1f - norm, 1f - norm, 1f);
        }

        // clamp u,v into texture bounds in case subsampling
        int uu = Mathf.Clamp(u, 0, tofWidth - 1);
        int vv = Mathf.Clamp(v, 0, tofHeight - 1);
        depthDebugTexture.SetPixel(uu, vv, col);
    }

    // -----------------------
    // Episode hooks etc (kept minimal)
    // -----------------------
    public override void OnEpisodeBegin()
    {
        // 直前エピソードのログ出力
        Logger();
        actionStepCount = 0;
        timeUpFlg = 1;
        collisionCountLog = 0;
        episodeReward = 0.0f;
        episodeCountAll += 1;
        
        rBody1.angularVelocity = Vector3.zero;
        rBody1.velocity = Vector3.zero;
        rBody2.angularVelocity = Vector3.zero;
        rBody2.velocity = Vector3.zero;
        rBody3.angularVelocity = Vector3.zero;
        rBody3.velocity = Vector3.zero;

        // --- 追加：フラグが true の場合のみ実行 ---
        if (useRandomObstacles)
        {
            RandomizeObstacles();
        }

        if (episodeCount1 == 0 && evalFlg == true)
        {
            evalFlg = false;
            evaluation(goalCountEval, episodeCount2);
            averageCollision(collisionCount, episodeCount2);
        }
        else if (episodeCount1 > 0)
        {
            episodeCount1 -= 1;
        }
        collisionCount[episodeCount2 - (episodeCount1 + 1)] = 0;

        float Robot_randomX = UnityEngine.Random.Range(0.1f, Robot_positionRandomRange);
        float Robot_randomZ = UnityEngine.Random.Range(0.1f, Robot_positionRandomRange);

        Body1.transform.position = new Vector3(0.0f + Robot_randomX, 0.1f, 0.1f + Robot_randomZ);
        Body1.transform.rotation = Quaternion.Euler(0.0f, UnityEngine.Random.Range(0, 90), 0.0f);
        Body2.transform.position = new Vector3(0.0f + Robot_randomX, 0.1f, 0.1f + Robot_randomZ);
        Body2.transform.rotation = Quaternion.Euler(0.0f, UnityEngine.Random.Range(0, 90), 0.0f);
        Body3.transform.position = new Vector3(0.0f + Robot_randomX, 0.1f, 0.1f + Robot_randomZ);
        Body3.transform.rotation = Quaternion.Euler(0.0f, UnityEngine.Random.Range(0, 90), 0.0f);


        // reset map if desired
        for (int x = 0; x < gridWidth; x++)
            for (int y = 0; y < gridHeight; y++)
            {
                explorationGrid[x, y] = ExplorationState.Unknown;
                blockedConfirmCounter[x, y] = 0;
            }

        UpdateMapTexture();
        RebuildOverlayBuffersFromMap();
    }

    private void RandomizeObstacles()
    {
        if (wallGroups == null || wallGroups.Length == 0) return;

        // 1. まず全ての壁グループを非表示にする
        foreach (var wall in wallGroups)
        {
            if (wall != null) wall.SetActive(false);
        }

        // 2. 5つのグループの中からランダムに1つを有効にする
        int randomIndex = UnityEngine.Random.Range(0, wallGroups.Length);
        GameObject selectedWall = wallGroups[randomIndex];
        
        if (selectedWall != null)
        {
            selectedWall.SetActive(true);
        }
    }

    public void EndThisEpisode()
    {
        EndEpisode();
        OnEndEpisode?.Invoke();
    }


    // 観察取得時に呼ばれる
    [SerializeField] private int expectedVectorObsSize = 452; // Behavior Parameters の Space Size と一致させる　基本１１ 1218 localmapsize10 441
    
    public override void CollectObservations(VectorSensor sensor)
    {
        int count = 0;
        //vector observation space size =11 位置・速度・姿勢（現状維持）
        sensor.AddObservation(agentCamera.transform.position.x); count++; //SnakeRobotAgentのX座標
        sensor.AddObservation(agentCamera.transform.position.z); count++; //SnakeRobotAgentのZ座標
        sensor.AddObservation(rBody1.velocity.x); count++; //Body1のX速度
        sensor.AddObservation(rBody1.velocity.z); count++; //Body1のZ速度
        sensor.AddObservation(rBody2.velocity.x); count++; //Body2のX速度
        sensor.AddObservation(rBody2.velocity.z); count++; //Body2のZ速度
        sensor.AddObservation(rBody3.velocity.x); count++; //Body3のX速度
        sensor.AddObservation(rBody3.velocity.z); count++; //Body3のZ速度
        sensor.AddObservation(Body1.transform.eulerAngles.y); count++; //Body1のY角度
        sensor.AddObservation(Body2.transform.eulerAngles.y); count++; //Body2のY角度
        sensor.AddObservation(Body3.transform.eulerAngles.y); count++; //Body3のY角度

        // ロボットが現在いるグリッド座標を取得
        if (TryWorldToGrid(Body1.transform.position, out int robotGx, out int robotGz))
        {
            int minX = robotGx - LocalMapRadius;
            int maxX = robotGx + LocalMapRadius;
            int minZ = robotGz - LocalMapRadius;
            int maxZ = robotGz + LocalMapRadius;

            // ローカルウィンドウを走査
            for (int z = minZ; z <= maxZ; z++)
            {
                for (int x = minX; x <= maxX; x++)
                {
                    ExplorationState cellState;
                    
                    // グリッド範囲内かチェック (Terrain基準の固定マップなので範囲外は Unknown)
                    if (x >= 0 && x < gridWidth && z >= 0 && z < gridHeight)
                    {
                        cellState = explorationGrid[x, z];
                    }
                    else
                    {
                        // マップ範囲外の場合は Unknown (0) とする
                        cellState = ExplorationState.Unknown;
                    }

                    // 占有状態を float (0, 1, 2) としてセンサーに追加
                    // Unknown=0, Free=1, Blocked=2
                    sensor.AddObservation((float)cellState); 
                    count++;
                }
            }
        }
        else 
        {
            // ロボットがマップ外にいる場合 (予期しない事態) は、全て Unknown (0) で埋める
            int localMapSize = (LocalMapRadius * 2 + 1) * (LocalMapRadius * 2 + 1);
            for (int i = 0; i < localMapSize; i++)
            {
                sensor.AddObservation(0f);//11*11=121
                count++;
            }
        }

        Debug.Log("obsevations：" + count);
        // 余りを0でパディング
        PadObservations(sensor, count, expectedVectorObsSize);
    }
        // ユーティリティ: 余った分を0で埋める
    private void PadObservations(VectorSensor sensor, int currentCount, int expectedCount)
    {
        int pad = expectedCount - currentCount;
        if (pad <= 0) return;
        for (int i = 0; i < pad; i++)
        {
            sensor.AddObservation(0f);
        }
    }
    public override void OnActionReceived(ActionBuffers actionBuffers)// 2500 / 5 = 500回実行される
    {
        actionCount -= 1;

        // SnakeRobotに力を加える
        Vector3 firstLeftWheelControlSignal = Vector3.zero;
        Vector3 firstRightWheelControlSignal = Vector3.zero;
        Vector3 secondLeftWheelControlSignal = Vector3.zero;
        Vector3 secondRightWheelControlSignal = Vector3.zero;
        Vector3 thirdLeftWheelControlSignal = Vector3.zero;
        Vector3 thirdRightWheelControlSignal = Vector3.zero;

        // ブレーキを解除
        MappingaxleInfos[0].firstLeftWheel.brakeTorque = 0f;
        MappingaxleInfos[0].firstRightWheel.brakeTorque = 0f;
        MappingaxleInfos[0].secondLeftWheel.brakeTorque = 0f;
        MappingaxleInfos[0].secondRightWheel.brakeTorque = 0f;
        MappingaxleInfos[0].thirdLeftWheel.brakeTorque = 0f;
        MappingaxleInfos[0].thirdRightWheel.brakeTorque = 0f;

        // Discreteの場合
        // Agentが選択した行動を取得
        int firstLeftWheelAction = actionBuffers.DiscreteActions[0];
        int firstRightWheelAction = actionBuffers.DiscreteActions[1];
        int secondLeftWheelAction = actionBuffers.DiscreteActions[2];
        int secondRightWheelAction = actionBuffers.DiscreteActions[3];
        int thirdLeftWheelAction = actionBuffers.DiscreteActions[4];
        int thirdRightWheelAction = actionBuffers.DiscreteActions[5];

        // z軸が前進(1)後退(-1)
        // firstLeftWheel
        if (firstLeftWheelAction == 0)
        {
            firstLeftWheelControlSignal.z = 1.0f; //前進
        }
        else if (firstLeftWheelAction == 1)
        {
            firstLeftWheelControlSignal.z = -1.0f; //後退
        }
        else
        {
            MappingaxleInfos[0].firstLeftWheel.brakeTorque = 100f; //停止
        }

        // firstRightWheel
        if (firstRightWheelAction == 0)
        {
            firstRightWheelControlSignal.z = 1.0f; //前進
        }
        else if (firstRightWheelAction == 1)
        {
            firstRightWheelControlSignal.z = -1.0f; //後退
        }
        else
        {
            MappingaxleInfos[0].firstRightWheel.brakeTorque = 100f; //停止
        }

        // secondLeftWheel
        if (secondLeftWheelAction == 0)
        {
            secondLeftWheelControlSignal.z = 1.0f; //前進
        }
        else if (secondLeftWheelAction == 1)
        {
            secondLeftWheelControlSignal.z = -1.0f; //後退
        }
        else
        {
            MappingaxleInfos[0].secondLeftWheel.brakeTorque = 100f; //停止
        }

        // secondRightWheel
        if (secondRightWheelAction == 0)
        {
            secondRightWheelControlSignal.z = 1.0f; //前進
        }
        else if (secondRightWheelAction == 1)
        {
            secondRightWheelControlSignal.z = -1.0f; //後退
        }
        else
        {
            MappingaxleInfos[0].secondRightWheel.brakeTorque = 100f; //停止
        }

        // thirdLeftWheel
        if (thirdLeftWheelAction == 0)
        {
            thirdLeftWheelControlSignal.z = 1.0f; //前進
        }
        else if (thirdLeftWheelAction == 1)
        {
            thirdLeftWheelControlSignal.z = -1.0f; //後退
        }
        else
        {
            MappingaxleInfos[0].thirdLeftWheel.brakeTorque = 100f; //停止
        }

        // thirdRightWheel
        if (thirdRightWheelAction == 0)
        {
            thirdRightWheelControlSignal.z = 1.0f; //前進
        }
        else if (thirdRightWheelAction == 1)
        {
            thirdRightWheelControlSignal.z = -1.0f; //後退
        }
        else
        {
            MappingaxleInfos[0].thirdRightWheel.brakeTorque = 100f; //停止
        }

        // トルクをかける方向を決定
        float[] motor = new float[6];
        motor[0] = maxMotorTorque * firstLeftWheelControlSignal.z;
        motor[1] = maxMotorTorque * firstRightWheelControlSignal.z;
        motor[2] = maxMotorTorque * secondLeftWheelControlSignal.z;
        motor[3] = maxMotorTorque * secondRightWheelControlSignal.z;
        motor[4] = maxMotorTorque * thirdLeftWheelControlSignal.z;
        motor[5] = maxMotorTorque * thirdRightWheelControlSignal.z;

        // モーター操作
        MappingaxleInfos[0].firstLeftWheel.motorTorque = motor[0];
        MappingaxleInfos[0].firstRightWheel.motorTorque = motor[1];
        MappingaxleInfos[0].secondLeftWheel.motorTorque = motor[2];
        MappingaxleInfos[0].secondRightWheel.motorTorque = motor[3];
        MappingaxleInfos[0].thirdLeftWheel.motorTorque = motor[4];
        MappingaxleInfos[0].thirdRightWheel.motorTorque = motor[5];

        // 報酬の計算
        // 1. 探索ボーナス (新規探索セル数に応じて付与)
        // RaycastDepthMappingで計上した newlyExploredCount を使用
        float explorationReward = newlyExploredCount * ExploreRewardCoefficient;
        AddReward(explorationReward); // 未知領域の探索を促す
        episodeReward += explorationReward;
        // 2. 効率性ペナルティ (時間経過によるペナルティ)
        AddReward(TimePenalty); // 早く探索を終えることを促す (例: -0.0001f)
        episodeReward += TimePenalty;

        // SnakeRobotAgentが道路から落下した時
        if (Body1.transform.position.y < 0 && Body2.transform.position.y < 0 && Body3.transform.position.y < 0)
        {
            AddReward(-0.5f); // 報酬を-0.5点加算
            episodeReward += -0.5f;
            fallFlg = 1;
            timeUpFlg = 0;
            fallCount += 1; // フィールドから落下した回数をカウント
            EndThisEpisode();

        }
    }
    public void CollisionChecker(Collision collision)
    {
        //obstacles = 障害物 0717
        if (collision.gameObject.name.Contains("obstacles"))//瓦礫として用意した物のobjectの名前にする必要がある。
        {
            collisionCount[episodeCount2 - (episodeCount1 + 1)] += 1;
            AddReward(-0.1f); // 報酬を-0.05点加算
            episodeReward += -0.1f;
            collisionCountLog += 1;
        }

    }
    
    // ゴール到達回数、落下回数、時間切れ回数を算出
    public void evaluation(int goalCountEval, int episodeCount2)
    {
        // float successRate;
        int timeOut = 100 - (goalCountEval + fallCount); // 時間切れ回数を算出
        Debug.Log("到達回数[回]：" + goalCountEval);
        Debug.Log("落下回数[回]：" + fallCount);
        Debug.Log("時間切れ回数[回]：" + timeOut);

    }
    
    // 瓦礫に衝突した回数（平均）を算出
    public void averageCollision(int[] collisionCount, int episodeCount2)
    {
        float avgCollision = 0.0f;

        for (int i = 0; i < episodeCount2; i++)
        {
            avgCollision += collisionCount[i];
            //Debug.Log("瓦礫に衝突した回数[回]：" + avgCollision);
        }
        // avgCollision = avgCollision / episodeCount2;

        // Debug.Log("瓦礫に衝突した回数[回]（平均）：" + avgCollision);
        Debug.Log("瓦礫に衝突した回数[回]：" + avgCollision);
    }

    // -----------------------
    // Exploration Rate Calculation
    // -----------------------
    private float CalculateExplorationRate()
    {
        int exploredCount = 0;
        // gridWidthとgridHeightはStartで初期化済み [1]
        totalMapCells = gridWidth * gridHeight; // マップ全体のセル総数

        for (int x = 0; x < gridWidth; x++)
        {
            for (int z = 0; z < gridHeight; z++)
            {
                // Free (1) または Blocked (2) の場合、探索済みと見なす [2]
                if (explorationGrid[x, z] == ExplorationState.Free || 
                    explorationGrid[x, z] == ExplorationState.Blocked)
                {
                    exploredCount++;
                }
            }
        }

        exploredCellCount = exploredCount;

        if (totalMapCells == 0) return 0f;

        // 探索率 (%) を返す
        return ((float)exploredCount / (float)totalMapCells) * 100f;
    }

        // 既存Loggerを最小変更で流用（設定行だけカメラ用に）
    private static string logFilePath = null;
    private static List<string> logBuffer = new List<string>();
    private static readonly object logFileLock = new object();
    private const int BufferLimit = 5;
    private static bool isLogFilePathInitialized = false;
    public string logBaseDir = @"D:\LAB_Drive\Data\HarukiYamaguchi\Logs";

    public void Logger()
    {
        if (!isLogFilePathInitialized)
        {
            if (!Directory.Exists(logBaseDir))
                Directory.CreateDirectory(logBaseDir);

            logFilePath = GetNextAvailableFileNameInDir(logBaseDir, "TrainLog_Cam", ".csv");
            isLogFilePathInitialized = true;


            bool newFile = !File.Exists(logFilePath);
            if (newFile)
            {
                string config = $"Config,cellSize,{totalMapCells}";
                File.AppendAllText(logFilePath, config + Environment.NewLine);

                string header = "EpisodeIndex,Steps,exploredCellCount,Reward,Collisions,Fall,Timeout,";
                File.AppendAllText(logFilePath, header + Environment.NewLine);
            }
        }

        try
        {
            if (episodeCountAll > 0)
            {

                string data = string.Format(
                "{0},{1},{2},{3},{4},{5},{6}",
                episodeCountAll,
                actionStepCount * 5,
                exploredCellCount,
                episodeReward,
                collisionCountLog,
                fallFlg,
                timeUpFlg
                );

                lock (logFileLock)
                {
                    logBuffer.Add(data);
                    if (logBuffer.Count >= BufferLimit)
                    {
                        File.AppendAllLines(logFilePath, logBuffer);
                        logBuffer.Clear();
                    }
                }
            }
        }
        catch (Exception ex)
        {
            Debug.LogError($"ログ書き込みエラー: {ex.Message}");
        }
    }
    private static string GetNextAvailableFileNameInDir(string baseDir, string baseFileName, string fileExtension)
    {
        int fileIndex = 1;
        string path;
        do
        {
            string fileName = $"{baseFileName}{fileIndex}{fileExtension}";
            path = Path.Combine(baseDir, fileName);
            fileIndex++;
        } while (File.Exists(path));
        return path;
    }
}