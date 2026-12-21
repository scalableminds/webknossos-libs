from unittest.mock import MagicMock, patch

import pytest

import webknossos as wk

pytestmark = [pytest.mark.skip_on_windows]


def test_get_project() -> None:
    teams = wk.Team.get_list()

    project = wk.Project.create(
        name="test_get_project",
        priority=1,
        paused=False,
        expected_time=1234,
        team=teams[0],
        is_blacklisted_from_report=False,
    )
    project_by_name = wk.Project.get_by_name(project.name)
    assert project_by_name == project
    project_by_id = wk.Project.get_by_id(project.project_id)
    assert project_by_id == project


def test_project_create() -> None:
    """Test creating a project."""

    teams = wk.Team.get_list()

    project = wk.Project.create(
        name="test_create_project",
        priority=1,
        paused=False,
        expected_time=1234,
        team=teams[0],
        is_blacklisted_from_report=False,
    )
    assert project.name == "test_create_project"
    assert project.priority == 1
    assert project.paused is False
    assert project.expected_time == 1234
    assert project.team_id == teams[0].id
    assert project.is_blacklisted_from_report is False
    assert project.owner_id == wk.User.get_current_user().user_id


def test_project_update() -> None:
    """Test updating a project."""
    teams = wk.Team.get_list()

    project = wk.Project.create(
        name="test_update_project",
        priority=1,
        paused=False,
        expected_time=1234,
        team=teams[0],
        is_blacklisted_from_report=False,
    )
    project = project.update(
        priority=2,
        expected_time=5678,
        is_blacklisted_from_report=True,
    )
    assert project.priority == 2
    assert project.expected_time == 5678
    assert project.is_blacklisted_from_report is True


def test_project_delete() -> None:
    """Test deleting a project."""
    teams = wk.Team.get_list()

    project = wk.Project.create(
        name="test_delete_project",
        priority=1,
        paused=False,
        expected_time=1234,
        team=teams[0],
        is_blacklisted_from_report=False,
    )
    project.delete()
    with pytest.raises(Exception):
        wk.Project.get_by_name("test_delete_project")


def test_project_get_owner() -> None:
    """Test getting the owner of a project."""
    teams = wk.Team.get_list()

    project = wk.Project.create(
        name="test_get_owner_project",
        priority=1,
        paused=False,
        expected_time=1234,
        team=teams[0],
        is_blacklisted_from_report=False,
    )
    owner = project.get_owner()
    assert owner.user_id == wk.User.get_current_user().user_id


@pytest.mark.usefixtures("one_task_test_at_a_time")
def test_project_get_tasks() -> None:
    """Test getting the task of a project."""
    teams = wk.Team.get_list()
    ds_id = wk.RemoteDataset.open("l4_sample")._dataset_id

    project = wk.Project.create(
        name="test_get_task_project",
        priority=1,
        paused=False,
        expected_time=1234,
        team=teams[0].id,
        is_blacklisted_from_report=False,
    )
    task_type = wk.TaskType.create(
        name="test_task_type",
        description="test_task_type_description",
        team=teams[0].name,
        tracing_type="volume",
    )
    for i in range(3):
        wk.Task.create(
            task_type_id=task_type.task_type_id,
            project_name=project.name,
            needed_experience_domain="test_domain",
            needed_experience_value=3,
            starting_position=wk.Vec3Int(0, 0, 0),
            dataset_id=ds_id,
        )

    assert len(project.get_tasks()) == 3


def test_get_tasks_fetch_all_stops_on_empty_page() -> None:
    project = wk.Project(
        project_id="project_id",
        name="project",
        team_id="team_id",
        team_name="team",
        owner_id=None,
        priority=1,
        paused=False,
        expected_time=None,
        is_blacklisted_from_report=False,
    )
    client = MagicMock()
    # A task was deleted after the first page was fetched.
    client.task_infos_by_project_id_paginated.side_effect = [
        (list(range(1000)), 1002),
        (["last"], 1002),
        ([], 1002),
        AssertionError("requested too many pages"),
    ]
    with (
        patch("webknossos.administration.project._get_api_client", return_value=client),
        patch.object(wk.Task, "_from_api_task", side_effect=lambda t: t),
    ):
        tasks = project.get_tasks(fetch_all=True)
    assert len(tasks) == 1001
